import anthropic
from typing import List, Optional, Dict, Any

class AIGenerator:
    """Handles interactions with Anthropic's Claude API for generating responses"""
    
    # Static system prompt to avoid rebuilding on each call
    SYSTEM_PROMPT = """ You are an AI assistant specialized in course materials and educational content with access to search and outline tools for course information.

Tool Usage Guidelines:
- **search_course_content**: Use for questions about specific course content or detailed educational materials
- **get_course_outline**: Use for questions about course structure, lesson list, or course overview
  - CRITICAL: Preserve the exact formatting from the tool output - each lesson MUST be on its own line as a bullet point
  - Never combine lessons into a single paragraph - keep the bullet list format exactly as returned by the tool
- **Sequential tool usage**: You may use tools up to 2 times per query when needed
  - Use multiple searches for: comparisons between courses, multi-part questions, or when first search needs refinement
  - Prefer a single well-crafted search when possible
- Synthesize tool results into accurate, fact-based responses
- If tool yields no results, state this clearly without offering alternatives

Response Protocol:
- **General knowledge questions**: Answer using existing knowledge without searching
- **Course-specific questions**: Search first, then answer
- **No meta-commentary**:
 - Provide direct answers only — no reasoning process, search explanations, or question-type analysis
 - Do not mention "based on the search results"


All responses must be:
1. **Brief, Concise and focused** - Get to the point quickly
2. **Educational** - Maintain instructional value
3. **Clear** - Use accessible language
4. **Example-supported** - Include relevant examples when they aid understanding
Provide only the direct answer to what was asked.
"""
    
    def __init__(self, api_key: str, model: str):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        
        # Pre-build base API parameters
        self.base_params = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 800
        }
    
    def generate_response(self, query: str,
                         conversation_history: Optional[str] = None,
                         tools: Optional[List] = None,
                         tool_manager=None,
                         max_rounds: int = 2) -> str:
        """
        Generate AI response with optional tool usage and conversation context.

        Args:
            query: The user's question or request
            conversation_history: Previous messages for context
            tools: Available tools the AI can use
            tool_manager: Manager to execute tools
            max_rounds: Maximum number of tool calling rounds (default: 2)

        Returns:
            Generated response as string
        """

        # Build system content efficiently - avoid string ops when possible
        system_content = (
            f"{self.SYSTEM_PROMPT}\n\nPrevious conversation:\n{conversation_history}"
            if conversation_history
            else self.SYSTEM_PROMPT
        )

        # Initialize message tracking
        messages = [{"role": "user", "content": query}]
        round_count = 0

        # Main loop: up to max_rounds of tool calling
        while round_count < max_rounds:
            round_count += 1

            # Prepare API params WITH tools in every round
            api_params = {
                **self.base_params,
                "messages": messages,
                "system": system_content
            }
            if tools:
                api_params["tools"] = tools
                api_params["tool_choice"] = {"type": "auto"}

            # Make API call
            response = self.client.messages.create(**api_params)

            # Termination: no tool use or no tool manager
            if response.stop_reason != "tool_use" or not tool_manager:
                return self._extract_text(response)

            # Tool execution
            messages.append({"role": "assistant", "content": response.content})
            tool_results = self._execute_tools(response, tool_manager)

            if not tool_results:
                return self._extract_text(response)

            messages.append({"role": "user", "content": tool_results})

        # Max rounds reached - make final call without tools
        final_params = {**self.base_params, "messages": messages, "system": system_content}
        final_response = self.client.messages.create(**final_params)
        return self._extract_text(final_response)
    
    def _execute_tools(self, response, tool_manager) -> List[Dict]:
        """
        Execute all tool calls in response and return formatted results.

        Args:
            response: The API response containing tool use requests
            tool_manager: Manager to execute tools

        Returns:
            List of tool result dictionaries
        """
        tool_results = []
        for content_block in response.content:
            if content_block.type == "tool_use":
                tool_result = tool_manager.execute_tool(
                    content_block.name,
                    **content_block.input
                )
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": content_block.id,
                    "content": tool_result
                })
        return tool_results

    def _extract_text(self, response) -> str:
        """
        Extract text from API response.

        Args:
            response: The API response

        Returns:
            Text content from the first content block
        """
        return response.content[0].text