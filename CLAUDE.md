# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A Retrieval-Augmented Generation (RAG) system for answering questions about course materials. Uses ChromaDB for vector storage, Anthropic's Claude API for AI responses, and FastAPI for the backend. The frontend is a static HTML/CSS/JavaScript interface.

## Development Commands

### Running the Application

```bash
# Quick start (creates docs directory, starts server)
./run.sh

# Manual start from backend directory
cd backend && uv run uvicorn app:app --reload --port 8000
```

The application serves at:
- Web Interface: `http://localhost:8000`
- API Documentation: `http://localhost:8000/docs`

### Dependency Management

```bash
# Install dependencies
uv sync

# Add a new dependency
uv add <package-name>
```

### Environment Setup

Create `.env` file in root directory:
```
ANTHROPIC_API_KEY=your-anthropic-api-key-here
```

## Architecture

### Core RAG System Flow

1. **Document Processing** (`document_processor.py`): Parses course documents with expected format (Course Title, Course Link, Course Instructor, then Lesson markers). Chunks text using sentence-based splitting with configurable overlap.

2. **Vector Storage** (`vector_store.py`): Maintains two ChromaDB collections:
   - `course_catalog`: Course metadata (title, instructor, course link, lessons JSON)
   - `course_content`: Content chunks with course_title, lesson_number, chunk_index metadata

3. **Search Tool System** (`search_tools.py`): Provides Claude with `search_course_content` tool that supports:
   - Semantic course name matching (partial matches work)
   - Optional lesson number filtering
   - Returns formatted results with course/lesson context

4. **AI Generator** (`ai_generator.py`): Handles Claude API calls with:
   - Tool calling support for course searches
   - Conversation history integration
   - System prompt enforcing concise, educational responses

5. **Session Management** (`session_manager.py`): Tracks conversation history per session (configurable max_history, default 2 exchanges)

6. **RAG System Orchestrator** (`rag_system.py`): Main coordinator that:
   - Initializes all components
   - Handles document ingestion from folders
   - Processes queries using AI generator + search tools
   - Prevents duplicate course ingestion by checking existing titles

### Document Format

Course documents (`.txt`, `.pdf`, `.docx`) must follow this structure:
```
Course Title: [title]
Course Link: [url]
Course Instructor: [name]

Lesson 0: [lesson title]
Lesson Link: [url]
[lesson content...]

Lesson 1: [lesson title]
Lesson Link: [url]
[lesson content...]
```

### FastAPI Application (`app.py`)

- **Startup Event**: Auto-loads documents from `../docs` directory
- **POST /api/query**: Processes user queries, returns answer + sources + session_id
- **GET /api/courses**: Returns course analytics (total count, titles)
- **Static Files**: Serves frontend from `../frontend` directory with no-cache headers in development

### Configuration (`config.py`)

Key settings in `Config` dataclass:
- `ANTHROPIC_MODEL`: "claude-sonnet-4-20250514"
- `EMBEDDING_MODEL`: "all-MiniLM-L6-v2" (sentence-transformers)
- `CHUNK_SIZE`: 800 characters
- `CHUNK_OVERLAP`: 100 characters
- `MAX_RESULTS`: 5 search results per query
- `MAX_HISTORY`: 2 conversation exchanges

### Data Models (`models.py`)

- `Lesson`: lesson_number, title, lesson_link
- `Course`: title (unique ID), course_link, instructor, lessons list
- `CourseChunk`: content, course_title, lesson_number, chunk_index

## Key Design Patterns

### Two-Collection Vector Storage Strategy
The system separates course metadata (catalog) from content (chunks) to enable:
- Fast course name resolution via semantic search on catalog
- Efficient content retrieval with course/lesson filters
- Avoidance of duplicate course ingestion by checking catalog

### Tool-Based Search Pattern
Claude uses Anthropic tool calling to search courses rather than receiving pre-retrieved context. This allows:
- Dynamic search based on query understanding
- Course name and lesson filtering at AI's discretion
- Source tracking through `ToolManager.get_last_sources()`

### Chunk Context Enhancement
Each chunk is prefixed with contextual information:
- First chunk of lesson: `"Lesson {N} content: {chunk}"`
- Subsequent chunks: `"Course {title} Lesson {N} content: {chunk}"`

This ensures retrieved chunks are self-documenting when used as RAG context.

### Session-Based Conversation
The system maintains conversation context via `SessionManager` but limits history to avoid context bloat (default: 2 exchanges = 4 messages). Sessions are created automatically if not provided in query requests.

## Important Implementation Notes

- **Duplicate Prevention**: `add_course_folder` checks existing course titles before processing to avoid re-ingesting
- **ChromaDB Persistence**: Database stored at `./chroma_db` relative to backend directory
- **Error Handling**: Vector search returns `SearchResults` objects with optional error messages
- **Windows Compatibility**: README specifies Git Bash for running commands on Windows
- **CORS**: Wide-open CORS policy (`allow_origins=["*"]`) for development
- **Static Files**: Custom `DevStaticFiles` class adds no-cache headers in development mode
