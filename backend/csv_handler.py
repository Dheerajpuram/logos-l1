import os
import pandas as pd
from langchain_community.chat_models import ChatOllama
from utils import generate_forecast_plot
import matplotlib.pyplot as plt
import uuid
import re

def answer_from_csv(query: str, selected_files: list[str] = [], plotting_intent: bool = False, periods: int = 365, chart_type: str = 'line') -> dict:
    """Answers a question from a structured data file (CSV or Excel), with an option to generate a forecast plot."""
    data_dir = "/Users/dheeraj/Desktop/finalmp/data"
    
    if not selected_files:
        return {"error": "Please select a file to query."}

    file_name = None
    for file in selected_files:
        if file.endswith('.csv') or file.endswith('.xlsx'):
            file_name = file
            break
    
    if not file_name:
        return {"error": "No CSV or Excel file was selected."}

    file_path = os.path.join(data_dir, file_name)

    try:
        if file_name.endswith('.csv'):
            df = pd.read_csv(file_path, encoding='utf-8-sig', sep=',', engine='python')
        else:
            df = pd.read_excel(file_path)
    except Exception as e:
        return {"error": f"Error reading file: {e}"}

    # --- Forecasting and Plotting Logic ---
    if plotting_intent:
        forecasting_keywords = ["forecast", "predict", "project"]
        is_forecasting = any(keyword in query.lower() for keyword in forecasting_keywords)

        if is_forecasting:
            print(f"--- Forecasting intent detected. Attempting to generate forecast... ---")
            return generate_forecast_plot(df, file_name, periods)
        else:
            # Deterministic plotting logic
            print(f"--- Generating '{chart_type}' chart using deterministic logic... ---")
            try:
                # Extract the column name from the query (simple approach)
                # This assumes the query is something like "pie chart for campaign_type"
                match = re.search(r'for ([\w_]+)', query)
                if not match:
                    return {"error": "Could not determine the column to plot. Please specify the column, e.g., 'pie chart for my_column'."}
                
                column_to_plot = match.group(1)

                if column_to_plot not in df.columns:
                    return {"error": f"Column '{column_to_plot}' not found in the selected file."}

                if chart_type == 'pie':
                    counts = df[column_to_plot].value_counts()
                    plt.pie(counts, labels=counts.index, autopct='%1.1f%%')
                    plt.title(f'{column_to_plot.replace("_", " ").title()} Distribution')
                
                elif chart_type == 'bar':
                    counts = df[column_to_plot].value_counts()
                    counts.plot(kind='bar')
                    plt.title(f'{column_to_plot.replace("_", " ").title()} Distribution')
                    plt.ylabel('Count')
                    plt.xlabel(column_to_plot.replace("_", " ").title())
                    plt.xticks(rotation=45, ha='right')

                # Add other chart types here if needed
                else: # Default to line, which may not be suitable for categorical data
                    return {"error": f"'{chart_type}' chart is not suitable for the categorical column '{column_to_plot}'. Try 'pie' or 'bar'."}

                plot_filename = f"plot_{uuid.uuid4()}.png"
                temp_plot_dir = os.path.join("/Users/dheeraj/Desktop/finalmp", "temp_plots")
                plot_path_for_backend = os.path.join(temp_plot_dir, plot_filename)
                
                os.makedirs(os.path.dirname(plot_path_for_backend), exist_ok=True)
                
                plt.savefig(plot_path_for_backend, dpi=100, bbox_inches='tight')
                plt.close()

                plot_path_for_frontend = f"/api/plots/{plot_filename}"

                return {"answer": f"Generated a {chart_type} chart for '{column_to_plot}'.", "image_path": plot_path_for_frontend}

            except Exception as e:
                return {"error": f"Error generating plot: {e}"}


    # --- Dynamic Pandas Code Generation Logic ---
    else:
        llm = ChatOllama(model="phi3:mini")
        print("--- [LLM Call]: Accessing local model 'phi3:mini' ---")
        
        prompt = f"""
        You are a data analysis expert. Your task is to generate ONLY Python code (using the pandas library) to answer the user's query.
        The data is already loaded into a pandas DataFrame named 'df'.

        User Query: "{query}"

        DataFrame Head:
        {df.head().to_string()}

        Instructions:
        1. Generate pandas code to answer the query.
        2. The final result MUST be stored in a variable named 'result'.
        3. The 'result' can be a DataFrame, a Series, or a single value (like a number or string).
        4. Do NOT include any code to read the data (e.g., pd.read_csv). The DataFrame 'df' is already available.
        5. Your response MUST contain ONLY the Python code. DO NOT include any explanations, markdown formatting (like ```python), comments, or any other text whatsoever.
        """
        
        try:
            print("--- Generating pandas code... ---")
            code_response = llm.invoke(prompt)
            generated_code_raw = code_response.content.strip()

            # Robust code extraction
            match = re.search(r"```python\n(.*?)```", generated_code_raw, re.DOTALL)
            if match:
                generated_code = match.group(1).strip()
            else:
                generated_code = generated_code_raw.split('\n')[0].strip()

            print(f"--- Extracted code:\n{generated_code} ---")

            # Execute the generated code
            local_vars = {"df": df, "pd": pd}
            exec(generated_code, {}, local_vars)
            result = local_vars.get('result')

            if isinstance(result, pd.DataFrame):
                # Convert DataFrame to a list of dictionaries for JSON serialization
                return {"answer": result.to_dict(orient='records')}
            elif isinstance(result, pd.Series):
                return {"answer": result.to_dict()}
            else:
                return {"answer": str(result)}

        except Exception as e:
            return {"error": f"Error executing generated code: {e}"}
