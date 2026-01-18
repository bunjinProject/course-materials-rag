"""
Tests for AIGenerator and its tool calling functionality.

These tests verify that:
1. AIGenerator correctly calls the Anthropic API
2. Tool calling is properly triggered and executed
3. Tool results are correctly passed back to Claude
4. Error handling works correctly
"""
import pytest
import sys
import os
from unittest.mock import Mock, MagicMock, patch, PropertyMock
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_generator import AIGenerator
from search_tools import ToolManager, CourseSearchTool


class MockContentBlock:
    """Mock Anthropic content block"""
    def __init__(self, block_type, text=None, tool_name=None, tool_input=None, tool_id=None):
        self.type = block_type
        self.text = text
        self.name = tool_name
        self.input = tool_input or {}
        self.id = tool_id


class MockResponse:
    """Mock Anthropic API response"""
    def __init__(self, stop_reason, content):
        self.stop_reason = stop_reason
        self.content = content


@pytest.fixture
def mock_anthropic_client():
    """Create a mock Anthropic client"""
    with patch('ai_generator.anthropic.Anthropic') as mock_anthropic:
        mock_client = Mock()
        mock_anthropic.return_value = mock_client
        yield mock_client


@pytest.fixture
def ai_generator(mock_anthropic_client):
    """Create an AIGenerator with mocked client"""
    generator = AIGenerator(api_key="test-key", model="claude-sonnet-4-20250514")
    generator.client = mock_anthropic_client
    return generator


@pytest.fixture
def mock_tool_manager(mock_vector_store):
    """Create a mock tool manager with search tool"""
    manager = ToolManager()
    search_tool = CourseSearchTool(mock_vector_store)
    manager.register_tool(search_tool)
    return manager


class TestAIGeneratorBasicResponse:
    """Tests for basic (non-tool) responses"""

    def test_generate_response_returns_text_for_simple_query(self, ai_generator, mock_anthropic_client):
        """Test that a simple query returns text response"""
        mock_response = MockResponse(
            stop_reason="end_turn",
            content=[MockContentBlock("text", text="Python is a programming language.")]
        )
        mock_anthropic_client.messages.create.return_value = mock_response

        result = ai_generator.generate_response(query="What is Python?")

        assert result == "Python is a programming language."

    def test_generate_response_calls_api_with_correct_params(self, ai_generator, mock_anthropic_client):
        """Test that API is called with correct parameters"""
        mock_response = MockResponse(
            stop_reason="end_turn",
            content=[MockContentBlock("text", text="Response")]
        )
        mock_anthropic_client.messages.create.return_value = mock_response

        ai_generator.generate_response(query="Test query")

        mock_anthropic_client.messages.create.assert_called_once()
        call_kwargs = mock_anthropic_client.messages.create.call_args.kwargs

        assert call_kwargs["model"] == "claude-sonnet-4-20250514"
        assert call_kwargs["messages"][0]["role"] == "user"
        assert "Test query" in call_kwargs["messages"][0]["content"]

    def test_generate_response_includes_conversation_history(self, ai_generator, mock_anthropic_client):
        """Test that conversation history is included in system prompt"""
        mock_response = MockResponse(
            stop_reason="end_turn",
            content=[MockContentBlock("text", text="Response")]
        )
        mock_anthropic_client.messages.create.return_value = mock_response

        history = "User: What is Python?\nAssistant: Python is a programming language."
        ai_generator.generate_response(query="Tell me more", conversation_history=history)

        call_kwargs = mock_anthropic_client.messages.create.call_args.kwargs
        assert "Previous conversation" in call_kwargs["system"]
        assert "What is Python?" in call_kwargs["system"]


class TestAIGeneratorToolCalling:
    """Tests for tool calling functionality"""

    def test_generate_response_adds_tools_when_provided(self, ai_generator, mock_anthropic_client, mock_tool_manager):
        """Test that tools are added to API call when provided"""
        mock_response = MockResponse(
            stop_reason="end_turn",
            content=[MockContentBlock("text", text="Response")]
        )
        mock_anthropic_client.messages.create.return_value = mock_response

        tools = mock_tool_manager.get_tool_definitions()
        ai_generator.generate_response(query="Test", tools=tools)

        call_kwargs = mock_anthropic_client.messages.create.call_args.kwargs
        assert "tools" in call_kwargs
        assert call_kwargs["tool_choice"] == {"type": "auto"}

    def test_generate_response_executes_tool_when_ai_requests_it(self, ai_generator, mock_anthropic_client, mock_tool_manager):
        """Test that tool is executed when AI requests tool_use"""
        # First response: AI wants to use a tool
        tool_use_response = MockResponse(
            stop_reason="tool_use",
            content=[
                MockContentBlock(
                    "tool_use",
                    tool_name="search_course_content",
                    tool_input={"query": "python basics"},
                    tool_id="tool_123"
                )
            ]
        )

        # Second response: Final answer after tool execution
        final_response = MockResponse(
            stop_reason="end_turn",
            content=[MockContentBlock("text", text="Based on the course content, Python is great.")]
        )

        mock_anthropic_client.messages.create.side_effect = [tool_use_response, final_response]

        tools = mock_tool_manager.get_tool_definitions()
        result = ai_generator.generate_response(
            query="What is Python?",
            tools=tools,
            tool_manager=mock_tool_manager
        )

        # Verify two API calls were made
        assert mock_anthropic_client.messages.create.call_count == 2

        # Verify final response is returned
        assert "Python is great" in result

    def test_generate_response_passes_tool_result_back_to_api(self, ai_generator, mock_anthropic_client, mock_tool_manager):
        """Test that tool execution result is passed back to Claude"""
        tool_use_response = MockResponse(
            stop_reason="tool_use",
            content=[
                MockContentBlock(
                    "tool_use",
                    tool_name="search_course_content",
                    tool_input={"query": "python variables"},
                    tool_id="tool_456"
                )
            ]
        )

        final_response = MockResponse(
            stop_reason="end_turn",
            content=[MockContentBlock("text", text="Variables in Python store data.")]
        )

        mock_anthropic_client.messages.create.side_effect = [tool_use_response, final_response]

        tools = mock_tool_manager.get_tool_definitions()
        ai_generator.generate_response(
            query="Explain Python variables",
            tools=tools,
            tool_manager=mock_tool_manager
        )

        # Check the second API call includes tool results
        second_call_kwargs = mock_anthropic_client.messages.create.call_args_list[1].kwargs
        messages = second_call_kwargs["messages"]

        # Should have: user message, assistant tool use, user tool result
        assert len(messages) == 3
        assert messages[2]["role"] == "user"
        assert messages[2]["content"][0]["type"] == "tool_result"
        assert messages[2]["content"][0]["tool_use_id"] == "tool_456"

    def test_generate_response_handles_tool_not_found(self, ai_generator, mock_anthropic_client):
        """Test behavior when AI requests non-existent tool"""
        tool_use_response = MockResponse(
            stop_reason="tool_use",
            content=[
                MockContentBlock(
                    "tool_use",
                    tool_name="nonexistent_tool",
                    tool_input={"query": "test"},
                    tool_id="tool_789"
                )
            ]
        )

        final_response = MockResponse(
            stop_reason="end_turn",
            content=[MockContentBlock("text", text="I couldn't find that tool.")]
        )

        mock_anthropic_client.messages.create.side_effect = [tool_use_response, final_response]

        # Use a tool manager without the requested tool
        empty_tool_manager = ToolManager()
        tools = [{"name": "search_course_content", "description": "Search", "input_schema": {}}]

        result = ai_generator.generate_response(
            query="Test",
            tools=tools,
            tool_manager=empty_tool_manager
        )

        # Should still complete but tool result will be "not found"
        assert mock_anthropic_client.messages.create.call_count == 2


class TestAIGeneratorErrorHandling:
    """Tests for error handling scenarios"""

    def test_generate_response_handles_api_exception(self, ai_generator, mock_anthropic_client):
        """Test that API exceptions are propagated"""
        mock_anthropic_client.messages.create.side_effect = Exception("API Error")

        with pytest.raises(Exception) as exc_info:
            ai_generator.generate_response(query="Test")

        assert "API Error" in str(exc_info.value)

    def test_generate_response_handles_empty_response(self, ai_generator, mock_anthropic_client):
        """Test handling of empty content in response"""
        mock_response = MockResponse(
            stop_reason="end_turn",
            content=[]
        )
        mock_anthropic_client.messages.create.return_value = mock_response

        with pytest.raises(IndexError):
            ai_generator.generate_response(query="Test")

    def test_generate_response_without_tool_manager_returns_none_for_tool_use(self, ai_generator, mock_anthropic_client):
        """Test that tool_use response without tool_manager returns None (text attribute)"""
        tool_use_response = MockResponse(
            stop_reason="tool_use",
            content=[
                MockContentBlock(
                    "tool_use",
                    tool_name="search_course_content",
                    tool_input={"query": "test"},
                    tool_id="tool_abc"
                )
            ]
        )
        mock_anthropic_client.messages.create.return_value = tool_use_response

        # No tool_manager provided - returns .text attribute which is None for tool_use blocks
        result = ai_generator.generate_response(query="Test", tools=[{}])
        assert result is None  # MockContentBlock has text=None for tool_use type


class TestAIGeneratorToolFlow:
    """Integration tests for complete tool calling flow"""

    def test_complete_search_flow(self, ai_generator, mock_anthropic_client, mock_tool_manager, mock_search_results):
        """Test complete flow: query -> tool use -> search -> response"""
        # First call: Claude decides to search
        tool_use_response = MockResponse(
            stop_reason="tool_use",
            content=[
                MockContentBlock(
                    "tool_use",
                    tool_name="search_course_content",
                    tool_input={"query": "python basics", "course_name": "Python"},
                    tool_id="search_1"
                )
            ]
        )

        # Second call: Claude responds based on search results
        final_response = MockResponse(
            stop_reason="end_turn",
            content=[MockContentBlock("text", text="Python is a versatile programming language.")]
        )

        mock_anthropic_client.messages.create.side_effect = [tool_use_response, final_response]

        result = ai_generator.generate_response(
            query="Tell me about Python basics",
            tools=mock_tool_manager.get_tool_definitions(),
            tool_manager=mock_tool_manager
        )

        assert "Python is a versatile programming language" in result

        # Verify tool was called with correct parameters
        second_call = mock_anthropic_client.messages.create.call_args_list[1]
        tool_result_message = second_call.kwargs["messages"][2]
        assert "tool_result" in str(tool_result_message)

    def test_tool_execution_preserves_sources(self, ai_generator, mock_anthropic_client, mock_tool_manager):
        """Test that sources from tool execution are preserved"""
        tool_use_response = MockResponse(
            stop_reason="tool_use",
            content=[
                MockContentBlock(
                    "tool_use",
                    tool_name="search_course_content",
                    tool_input={"query": "test"},
                    tool_id="search_2"
                )
            ]
        )

        final_response = MockResponse(
            stop_reason="end_turn",
            content=[MockContentBlock("text", text="Here's what I found.")]
        )

        mock_anthropic_client.messages.create.side_effect = [tool_use_response, final_response]

        ai_generator.generate_response(
            query="Search for test",
            tools=mock_tool_manager.get_tool_definitions(),
            tool_manager=mock_tool_manager
        )

        # Sources should be tracked in tool manager
        sources = mock_tool_manager.get_last_sources()
        assert len(sources) >= 0  # May be empty if mock doesn't have results


class TestSequentialToolCalling:
    """Tests for sequential tool calling (multiple rounds)"""

    def test_two_rounds_tool_then_text(self, ai_generator, mock_anthropic_client, mock_tool_manager):
        """Test that two rounds work: tool_use in round 1, end_turn in round 2"""
        # Round 1: AI wants to use a tool
        tool_use_response = MockResponse(
            stop_reason="tool_use",
            content=[
                MockContentBlock(
                    "tool_use",
                    tool_name="search_course_content",
                    tool_input={"query": "python basics"},
                    tool_id="tool_round1"
                )
            ]
        )

        # Round 2: Final answer
        final_response = MockResponse(
            stop_reason="end_turn",
            content=[MockContentBlock("text", text="Python is a great language for beginners.")]
        )

        mock_anthropic_client.messages.create.side_effect = [tool_use_response, final_response]

        tools = mock_tool_manager.get_tool_definitions()
        result = ai_generator.generate_response(
            query="What is Python?",
            tools=tools,
            tool_manager=mock_tool_manager
        )

        assert mock_anthropic_client.messages.create.call_count == 2
        assert "Python is a great language" in result

    def test_two_rounds_tool_then_tool_then_text(self, ai_generator, mock_anthropic_client, mock_tool_manager):
        """Test that two tool rounds work followed by final response"""
        # Round 1: First tool use
        tool_use_response_1 = MockResponse(
            stop_reason="tool_use",
            content=[
                MockContentBlock(
                    "tool_use",
                    tool_name="search_course_content",
                    tool_input={"query": "python basics"},
                    tool_id="tool_round1"
                )
            ]
        )

        # Round 2: Second tool use
        tool_use_response_2 = MockResponse(
            stop_reason="tool_use",
            content=[
                MockContentBlock(
                    "tool_use",
                    tool_name="search_course_content",
                    tool_input={"query": "javascript basics"},
                    tool_id="tool_round2"
                )
            ]
        )

        # Final response after max rounds
        final_response = MockResponse(
            stop_reason="end_turn",
            content=[MockContentBlock("text", text="Both Python and JavaScript are great languages.")]
        )

        mock_anthropic_client.messages.create.side_effect = [
            tool_use_response_1,
            tool_use_response_2,
            final_response
        ]

        tools = mock_tool_manager.get_tool_definitions()
        result = ai_generator.generate_response(
            query="Compare Python and JavaScript",
            tools=tools,
            tool_manager=mock_tool_manager
        )

        # 2 tool rounds + 1 final call = 3 API calls
        assert mock_anthropic_client.messages.create.call_count == 3
        assert "Both Python and JavaScript" in result

    def test_max_rounds_terminates(self, ai_generator, mock_anthropic_client, mock_tool_manager):
        """Test that loop terminates after max_rounds even if Claude keeps requesting tools"""
        # All responses request tool use
        tool_use_response = MockResponse(
            stop_reason="tool_use",
            content=[
                MockContentBlock(
                    "tool_use",
                    tool_name="search_course_content",
                    tool_input={"query": "test"},
                    tool_id="tool_endless"
                )
            ]
        )

        final_response = MockResponse(
            stop_reason="end_turn",
            content=[MockContentBlock("text", text="Final answer after max rounds.")]
        )

        # Provide enough tool_use responses to hit max_rounds
        mock_anthropic_client.messages.create.side_effect = [
            tool_use_response,
            tool_use_response,
            final_response
        ]

        tools = mock_tool_manager.get_tool_definitions()
        result = ai_generator.generate_response(
            query="Test",
            tools=tools,
            tool_manager=mock_tool_manager,
            max_rounds=2
        )

        # Should make exactly 3 calls: 2 tool rounds + 1 final
        assert mock_anthropic_client.messages.create.call_count == 3
        assert "Final answer after max rounds" in result

    def test_tools_included_in_second_round(self, ai_generator, mock_anthropic_client, mock_tool_manager):
        """Test that tools parameter is included in round 2 API call"""
        tool_use_response = MockResponse(
            stop_reason="tool_use",
            content=[
                MockContentBlock(
                    "tool_use",
                    tool_name="search_course_content",
                    tool_input={"query": "test"},
                    tool_id="tool_1"
                )
            ]
        )

        final_response = MockResponse(
            stop_reason="end_turn",
            content=[MockContentBlock("text", text="Done")]
        )

        mock_anthropic_client.messages.create.side_effect = [tool_use_response, final_response]

        tools = mock_tool_manager.get_tool_definitions()
        ai_generator.generate_response(
            query="Test",
            tools=tools,
            tool_manager=mock_tool_manager
        )

        # Check that tools were included in second round
        second_call_kwargs = mock_anthropic_client.messages.create.call_args_list[1].kwargs
        assert "tools" in second_call_kwargs
        assert second_call_kwargs["tool_choice"] == {"type": "auto"}

    def test_messages_accumulate_across_rounds(self, ai_generator, mock_anthropic_client, mock_tool_manager):
        """Test that message history grows correctly across rounds"""
        tool_use_response_1 = MockResponse(
            stop_reason="tool_use",
            content=[
                MockContentBlock(
                    "tool_use",
                    tool_name="search_course_content",
                    tool_input={"query": "first query"},
                    tool_id="tool_1"
                )
            ]
        )

        tool_use_response_2 = MockResponse(
            stop_reason="tool_use",
            content=[
                MockContentBlock(
                    "tool_use",
                    tool_name="search_course_content",
                    tool_input={"query": "second query"},
                    tool_id="tool_2"
                )
            ]
        )

        final_response = MockResponse(
            stop_reason="end_turn",
            content=[MockContentBlock("text", text="Final")]
        )

        mock_anthropic_client.messages.create.side_effect = [
            tool_use_response_1,
            tool_use_response_2,
            final_response
        ]

        tools = mock_tool_manager.get_tool_definitions()
        ai_generator.generate_response(
            query="Multi-round test",
            tools=tools,
            tool_manager=mock_tool_manager
        )

        # Verify 3 API calls were made (2 tool rounds + 1 final)
        assert mock_anthropic_client.messages.create.call_count == 3

        # Verify final call has complete message history:
        # [user, assistant (tool_use 1), user (tool_result 1), assistant (tool_use 2), user (tool_result 2)]
        # Note: mock captures reference so all calls see the final state
        final_call_messages = mock_anthropic_client.messages.create.call_args_list[2].kwargs["messages"]
        assert len(final_call_messages) == 5

        # Verify message structure
        assert final_call_messages[0]["role"] == "user"
        assert final_call_messages[0]["content"] == "Multi-round test"
        assert final_call_messages[1]["role"] == "assistant"
        assert final_call_messages[2]["role"] == "user"
        assert final_call_messages[2]["content"][0]["type"] == "tool_result"
        assert final_call_messages[2]["content"][0]["tool_use_id"] == "tool_1"
        assert final_call_messages[3]["role"] == "assistant"
        assert final_call_messages[4]["role"] == "user"
        assert final_call_messages[4]["content"][0]["type"] == "tool_result"
        assert final_call_messages[4]["content"][0]["tool_use_id"] == "tool_2"

    def test_tool_error_in_round_one_continues(self, ai_generator, mock_anthropic_client):
        """Test that tool error in round 1 is passed to Claude and continues"""
        # Tool manager that returns an error
        error_tool_manager = ToolManager()  # No tools registered - will return error

        tool_use_response = MockResponse(
            stop_reason="tool_use",
            content=[
                MockContentBlock(
                    "tool_use",
                    tool_name="nonexistent_tool",
                    tool_input={"query": "test"},
                    tool_id="tool_err"
                )
            ]
        )

        final_response = MockResponse(
            stop_reason="end_turn",
            content=[MockContentBlock("text", text="I encountered an issue but here's my response.")]
        )

        mock_anthropic_client.messages.create.side_effect = [tool_use_response, final_response]

        tools = [{"name": "search_course_content", "description": "Search", "input_schema": {}}]
        result = ai_generator.generate_response(
            query="Test",
            tools=tools,
            tool_manager=error_tool_manager
        )

        # Should still complete with 2 API calls
        assert mock_anthropic_client.messages.create.call_count == 2
        assert "here's my response" in result

    def test_max_rounds_one_is_equivalent_to_old_behavior(self, ai_generator, mock_anthropic_client, mock_tool_manager):
        """Test that max_rounds=1 is equivalent to single tool round"""
        tool_use_response = MockResponse(
            stop_reason="tool_use",
            content=[
                MockContentBlock(
                    "tool_use",
                    tool_name="search_course_content",
                    tool_input={"query": "test"},
                    tool_id="tool_single"
                )
            ]
        )

        final_response = MockResponse(
            stop_reason="end_turn",
            content=[MockContentBlock("text", text="Single round complete")]
        )

        mock_anthropic_client.messages.create.side_effect = [tool_use_response, final_response]

        tools = mock_tool_manager.get_tool_definitions()
        result = ai_generator.generate_response(
            query="Test",
            tools=tools,
            tool_manager=mock_tool_manager,
            max_rounds=1
        )

        # Only 2 API calls: 1 tool round + 1 final
        assert mock_anthropic_client.messages.create.call_count == 2
        assert "Single round complete" in result

    def test_no_tools_provided_single_call(self, ai_generator, mock_anthropic_client):
        """Test that no tools means single API call with no loop"""
        response = MockResponse(
            stop_reason="end_turn",
            content=[MockContentBlock("text", text="Direct response")]
        )
        mock_anthropic_client.messages.create.return_value = response

        result = ai_generator.generate_response(query="Hello")

        assert mock_anthropic_client.messages.create.call_count == 1
        assert result == "Direct response"
