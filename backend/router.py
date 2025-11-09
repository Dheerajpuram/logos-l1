import os

def route_query(query: str, selected_files: list[str]) -> str:
    """
    Classifies the user's query based on file selection and returns the data source type.
    This is a deterministic, rule-based router.
    """
    print("--- Routing query using deterministic logic... ---")

    if not selected_files:
        print("--- No file selected. Defaulting to SQL. ---")
        return "SQL"
    
    # Get the extension of the first selected file
    first_file = selected_files[0]
    file_ext = os.path.splitext(first_file)[1].lower()

    if file_ext in ['.pdf', '.docx', '.txt']:
        print(f"--- Document file ({file_ext}) selected. Routing to RAG. ---")
        return "RAG"
    elif file_ext in ['.csv', '.xlsx', '.xls']:
        print(f"--- Spreadsheet file ({file_ext}) selected. Routing to CSV. ---")
        return "CSV"
    else:
        # Default to SQL if file type is unknown
        print(f"--- Unknown file type ({file_ext}). Defaulting to SQL. ---")
        return "SQL"