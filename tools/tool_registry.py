from langchain.tools import tool
import datetime


@tool
def get_current_time() -> str:
    """Returns the current date and time. Use when the user asks what time or date it is."""
    now = datetime.datetime.now()
    return now.strftime("Current time: %H:%M — Date: %A %d %B %Y")


@tool
def calculate(expression: str) -> str:
    """Safely evaluates a math expression and returns the result.
    Use when the user asks to calculate or solve a math problem.
    Input must be a valid math expression like '15 * 24 + 100'."""
    try:
        allowed_names = {"__builtins__": {}}
        result = eval(compile(expression, "<string>", "eval"), allowed_names)
        return f"Result: {result}"
    except Exception as e:
        return f"Could not calculate '{expression}': {str(e)}"


@tool
def search_web_stub(query: str) -> str:
    """Stub for web search. Returns a placeholder until a real search API is connected.
    Use when the user asks about recent news or current events."""
    return f"Web search for '{query}' is not yet connected. Tell the user you can answer from your training knowledge but cannot fetch live results."


@tool
def analyze_image_tool(url: str, question: str = "What is in this image?") -> str:
    """Analyze an image from a URL. Use this when the user shares an image link
    or asks about what is in an image. Input should be a valid image URL."""
    from vision.image_analyzer import analyze_image_from_url
    return analyze_image_from_url(url, question=question)


@tool
def analyze_document_tool(file_path: str, question: str = "Summarize this document") -> str:
    """Analyze a local document file (PDF, txt, or md). Use when the user mentions
    a file path or asks to read/analyze a document. Input should be a file path."""
    from vision.document_analyzer import analyze_document
    result = analyze_document(file_path, question=question)
    output = f"Summary:\n{result['summary']}"
    if result["key_points"]:
        output += "\n\nKey points:\n" + "\n".join([f"• {p}" for p in result["key_points"]])
    return output


AVAILABLE_TOOLS = [get_current_time, calculate, search_web_stub, analyze_image_tool, analyze_document_tool]

if __name__ == "__main__":
    print(f"Tools loaded: {[t.name for t in AVAILABLE_TOOLS]}")
