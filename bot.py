import streamlit as st
import pandas as pd
import tempfile
import os
import sqlite3
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import faiss
from dotenv import load_dotenv
import re
from typing import List, Tuple
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns

load_dotenv()

st.set_page_config(page_title="Adv Bot", page_icon="🤖", layout="wide")

for key, default in {
    "messages": [],
    "vector_index": None,
    "query_engine": None,
    "df": None,
    "db_conn": None,
    "table_name": "csv_data",
    "processed": False,
    "general_llm": None
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

def initialize_llm():
    try:
        return Ollama(model="llama2", request_timeout=120.0)
    except Exception as e:
        st.error(f"Error initializing LLM: {e}")
        return None

def initialize_embedding():
    try:
        return HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    except Exception as e:
        st.error(f"Error initializing embedding model: {e}")
        return None

def create_sql_database(df, table_name="csv_data"):
    conn = sqlite3.connect(':memory:', check_same_thread=False)
    df_clean = df.copy()
    df_clean.columns = [re.sub(r'[^a-zA-Z0-9_]', '_', col).strip('_') for col in df.columns]
    df_clean.to_sql(table_name, conn, index=False, if_exists='replace')
    return conn, df_clean.columns.tolist()

def detect_analytical_question(question):
    keywords = [
        'count', 'sum', 'average', 'avg', 'max', 'min', 'how many', 'total',
        'group by', 'where', 'select', 'from', 'percentage', 'ratio', 'filter',
        'sort', 'order by', 'join', 'above', 'below', 'greater than', 'less than',
        'records', 'data', 'dataset', 'column', 'row', 'table'
    ]
    q = question.lower()
    return any(k in q for k in keywords)

def detect_lookup_question(question):
    lookup_keywords = [
        'what is', 'what are', 'find', 'lookup', 'search', 'show me', 'get me',
        'tell me', 'display', 'which', 'who is', 'where is', 'when is',
        'order id', 'customer id', 'details', 'information about'
    ]
    q = question.lower()
    return any(k in q for k in lookup_keywords)

def detect_visualization_question(question):
    viz_keywords = [
        'graph', 'chart', 'plot', 'visualize', 'visualization', 'histogram',
        'bar chart', 'line chart', 'pie chart', 'scatter plot', 'distribution',
        'trend', 'pattern', 'correlation', 'heatmap', 'box plot'
    ]
    q = question.lower()
    return any(k in q for k in viz_keywords)

def is_dataset_related_question(question, df):
    if df is None:
        return False
    
    question_lower = question.lower()
    
    # Check for dataset-specific keywords
    dataset_keywords = [
        'data', 'dataset', 'csv', 'file', 'column', 'row', 'table',
        'record', 'field', 'attribute', 'order', 'customer', 'product',
        'transaction', 'sales', 'employee', 'user'
    ]
    
    # Check if question contains any column names
    column_matches = [col for col in df.columns if col.lower() in question_lower]
    
    # Check if question contains values that exist in the dataset
    value_matches = False
    for col in df.columns:
        if df[col].dtype == 'object':
            unique_values = df[col].dropna().astype(str).str.lower().unique()
            for value in unique_values[:10]:
                if value in question_lower and len(value) > 2:
                    value_matches = True
                    break
        if value_matches:
            break
    
    return any(kw in question_lower for kw in dataset_keywords) or column_matches or value_matches

def handle_lookup_question(question, df):
    """Handle lookup questions by searching through the dataset"""
    try:
        # Use RAG to find relevant information
        enhanced_prompt = f"""
        You are analyzing a CSV dataset to answer specific lookup questions.
        
        QUESTION: {question}
        
        Please search through the dataset and provide a direct, specific answer.
        If you're looking for specific records (like order IDs, customer details, etc.),
        provide the exact values from the dataset.
        
        Be precise and factual. If you find multiple matches, mention that and provide
        the most relevant ones. If you don't find an exact match, say so clearly.
        """
        
        if st.session_state.query_engine:
            response = st.session_state.query_engine.query(enhanced_prompt)
            return response.response
        else:
            return "Query engine not available for lookup."
            
    except Exception as e:
        return f"❌ Error handling lookup question: {e}"

def handle_visualization_question(question, df):
    
    try:
        # First, use SQL to get the data for visualization
        conn, cols = create_sql_database(df, st.session_state.table_name)
        llm = initialize_llm()
        if not llm:
            return "LLM not initialized."

        # Generate SQL query for visualization data
        viz_prompt = f"""
        Generate a SQLite SQL query to get data suitable for visualization based on this request:
        "{question}"

        The table name is `{st.session_state.table_name}`.
        Columns: {', '.join(cols)}
        
        Return ONLY the SQL query that will provide data for creating charts/graphs.
        Focus on aggregations and groupings that make sense for visualization.
        """
        
        raw_response = llm.complete(viz_prompt).text.strip()
        sql_query = re.sub(r'```sql|```', '', raw_response, flags=re.IGNORECASE).strip()
        
        # Extract SQL query
        match = re.search(r"(SELECT\s.+)", sql_query, re.IGNORECASE | re.DOTALL)
        if match:
            sql_query = match.group(1).strip()
        if ";" in sql_query:
            sql_query = sql_query.split(";")[0] + ";"

        # Execute query
        try:
            result_df = pd.read_sql_query(sql_query, conn)
        except Exception as e:
            return f"❌ SQL execution failed for visualization:\n\n```sql\n{sql_query}\n```\n\n**Error:** {e}"

        conn.close()

        if result_df.empty:
            return f"✅ Query executed but returned no data for visualization.\n\n```sql\n{sql_query}\n```"

        # Generate visualization based on the data
        visualization = create_visualization(result_df, question)
        
        response = f"✅ **Visualization Generated**\n\n"
        response += f"**Data Query:**\n```sql\n{sql_query}\n```\n\n"
        response += f"**Data Preview ({len(result_df)} rows):**\n```\n{result_df.head().to_string(index=False)}\n```\n\n"
        
        return response, visualization
        
    except Exception as e:
        return f"❌ Error handling visualization question: {e}", None

def create_visualization(df, question):
    try:
        # Determine the best chart type based on data shape and question
        num_cols = len(df.columns)
        question_lower = question.lower()
        
        # If only 2 columns, likely x-y relationship
        if num_cols == 2:
            x_col = df.columns[0]
            y_col = df.columns[1]
            
            # Check data types to determine chart type
            if df[y_col].dtype in ['int64', 'float64']:
                if df[x_col].dtype == 'object':
                    # Categorical x, numerical y -> Bar chart
                    fig = px.bar(df, x=x_col, y=y_col, title=f"{y_col} by {x_col}")
                else:
                    # Numerical x, numerical y -> Scatter plot
                    fig = px.scatter(df, x=x_col, y=y_col, title=f"{y_col} vs {x_col}")
            else:
                # Both categorical -> Count plot
                value_counts = df[x_col].value_counts().reset_index()
                value_counts.columns = [x_col, 'count']
                fig = px.bar(value_counts, x=x_col, y='count', title=f"Distribution of {x_col}")
        
        # If more columns, try to find the best visualization
        elif num_cols >= 3:
            # Look for numerical columns for y-axis
            numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
            categorical_cols = df.select_dtypes(include=['object']).columns
            
            if len(numerical_cols) >= 1 and len(categorical_cols) >= 1:
                # Use first numerical and first categorical
                y_col = numerical_cols[0]
                x_col = categorical_cols[0]
                fig = px.bar(df, x=x_col, y=y_col, title=f"{y_col} by {x_col}")
            elif len(numerical_cols) >= 2:
                # Scatter matrix for multiple numerical columns
                fig = px.scatter_matrix(df, dimensions=numerical_cols[:3], title="Scatter Matrix")
            else:
                # Default to bar chart of first column value counts
                value_counts = df[df.columns[0]].value_counts().reset_index()
                value_counts.columns = [df.columns[0], 'count']
                fig = px.bar(value_counts, x=df.columns[0], y='count', title=f"Distribution of {df.columns[0]}")
        
        else:
            # Single column - show distribution
            col = df.columns[0]
            if df[col].dtype in ['int64', 'float64']:
                fig = px.histogram(df, x=col, title=f"Distribution of {col}")
            else:
                value_counts = df[col].value_counts().reset_index()
                value_counts.columns = [col, 'count']
                fig = px.bar(value_counts, x=col, y='count', title=f"Distribution of {col}")
        
        # Update layout for better appearance
        fig.update_layout(
            height=500,
            showlegend=True,
            font=dict(size=12)
        )
        
        return fig
        
    except Exception as e:
        st.error(f"Error creating visualization: {e}")
        return None

def process_csv_file(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name
    df = pd.read_csv(tmp_file_path)
    os.unlink(tmp_file_path)
    return df

def create_vector_store(df, embed_model, filename="data_description.txt"):
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as text_file:
        text_file.write(f"Dataset has {df.shape[0]} rows and {df.shape[1]} columns.\n\n")
        text_file.write("Columns:\n")
        for col in df.columns:
            text_file.write(f"- {col} (dtype: {df[col].dtype})\n")
            if df[col].dtype == 'object':
                sample_values = df[col].dropna().unique()[:5]
                text_file.write(f"  Sample values: {list(sample_values)}\n")
            elif df[col].dtype in ['int64', 'float64']:
                text_file.write(f"  Range: {df[col].min()} to {df[col].max()}\n")
            text_file.write("\n")
        
        # Add sample data for better context
        text_file.write("Sample Data (first 15 rows):\n")
        text_file.write(df.head(15).to_string() + "\n\n")
        
        # Add data types summary for visualization context
        text_file.write("Data Types Summary:\n")
        text_file.write(f"Numerical columns: {list(df.select_dtypes(include=['int64', 'float64']).columns)}\n")
        text_file.write(f"Categorical columns: {list(df.select_dtypes(include=['object']).columns)}\n")
        
        text_file_path = text_file.name

    documents = SimpleDirectoryReader(input_files=[text_file_path]).load_data()
    node_parser = SentenceSplitter(chunk_size=1024, chunk_overlap=200)
    dimension = 384
    faiss_index = faiss.IndexFlatL2(dimension)
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    vector_index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
        transformations=[node_parser]
    )
    os.unlink(text_file_path)
    return vector_index

def handle_analytical_question(question, df):
    try:
        conn, cols = create_sql_database(df, st.session_state.table_name)
        llm = initialize_llm()
        if not llm:
            return "LLM not initialized."

        prompt = f"""
        Generate ONLY a valid SQLite SQL query (no text or explanation) to answer this question:
        "{question}"

        The table name is `{st.session_state.table_name}`.
        Columns: {', '.join(cols)}
        Return ONLY the SQL statement.
        """

        # Ask LLM
        raw_response = llm.complete(prompt).text.strip()

        # 1. Remove code fences like ```sql ... ```
        sql_query = re.sub(r'```sql|```', '', raw_response, flags=re.IGNORECASE).strip()

        # 2. If it still includes words like "Here is..." etc., extract starting at SELECT
        match = re.search(r"(SELECT\s.+)", sql_query, re.IGNORECASE | re.DOTALL)
        if match:
            sql_query = match.group(1).strip()

        # 3. Remove any trailing text after a semicolon if there's extra commentary
        if ";" in sql_query:
            sql_query = sql_query.split(";")[0] + ";"

        try:
            result = pd.read_sql_query(sql_query, conn)
        except Exception as e:
            return f"❌ SQL execution failed:\n\n```sql\n{sql_query}\n```\n\n**Error:** {e}"

        conn.close()

        if result.empty:
            return f"✅ Query executed successfully, but returned no results.\n\n```sql\n{sql_query}\n```"

        return f"✅ **SQL Query Executed Successfully**\n```sql\n{sql_query}\n```\n\n**Results:**\n```\n{result.to_string(index=False)}\n```"

    except Exception as e:
        return f"❌ Error handling analytical question: {e}"

def handle_general_question(question):
    try:
        if st.session_state.general_llm is None:
            st.session_state.general_llm = initialize_llm()
        
        llm = st.session_state.general_llm
        if not llm:
            return "LLM not available for general questions."
        
        # Enhanced prompt for general questions
        prompt = f"""
        You are a helpful AI assistant. Please answer the following question clearly and concisely.
        
        Question: {question}
        
        Please provide a well-structured, informative answer. If the question is about current events, 
        provide the most up-to-date information available in your knowledge.
        """
        
        response = llm.complete(prompt)
        return response.text.strip()
        
    except Exception as e:
        return f"❌ Error answering general question: {e}"

def display_chat_message(role, content):
    with st.chat_message(role):
        # Format content with proper markdown and code blocks
        if "```sql" in content or "```" in content:
            # Handle code blocks properly
            parts = content.split("```")
            for i, part in enumerate(parts):
                if i % 2 == 1:  # This is a code block
                    # Check if it's SQL
                    if part.startswith("sql"):
                        st.code(part[3:].strip(), language="sql")
                    else:
                        st.code(part, language="text")
                else:
                    if part.strip():
                        st.markdown(part)
        else:
            st.markdown(content)


st.title("📊 NehRagNam")

uploaded_file = st.file_uploader("Upload CSV file", type="csv")

if uploaded_file is not None:
    if not st.session_state.processed:
        with st.spinner("Processing data..."):
            llm = initialize_llm()
            embed_model = initialize_embedding()
            if llm and embed_model:
                df = process_csv_file(uploaded_file)
                vector_index = create_vector_store(df, embed_model)
                st.session_state.vector_index = vector_index
                st.session_state.query_engine = vector_index.as_query_engine(llm=llm)
                st.session_state.df = df
                st.session_state.db_conn, _ = create_sql_database(df)
                st.session_state.processed = True
        st.success("✅ Data loaded successfully!")

    df = st.session_state.df
    st.subheader("📈 Data Preview")
    st.dataframe(df.head(10), use_container_width=True)
    st.caption(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")

# Chat UI (always available)
st.subheader("💬 Chat Assistant")

# Display chat history
for message in st.session_state.messages:
    display_chat_message(message["role"], message["content"])

# Chat input (always available)
if prompt := st.chat_input("Ask a question about your data or anything else..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    display_chat_message("user", prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Determine the type of question and route accordingly
                if st.session_state.df is not None:
                    # We have a dataset loaded
                    if is_dataset_related_question(prompt, st.session_state.df):
                        # Question is about the dataset
                        if detect_visualization_question(prompt):
                            # Visualization question
                            response, visualization = handle_visualization_question(prompt, st.session_state.df)
                            display_chat_message("assistant", response)
                            st.session_state.messages.append({"role": "assistant", "content": response})
                            
                            # Display visualization if available
                            if visualization:
                                st.plotly_chart(visualization, use_container_width=True)
                                # Also store visualization info in message history
                                viz_message = f"{response}\n\n📊 **Visualization displayed above**"
                                st.session_state.messages[-1] = {"role": "assistant", "content": viz_message}
                            
                        elif detect_analytical_question(prompt):
                            response = handle_analytical_question(prompt, st.session_state.df)
                            display_chat_message("assistant", response)
                            st.session_state.messages.append({"role": "assistant", "content": response})
                        elif detect_lookup_question(prompt):
                            # Lookup/search question about the dataset
                            response = handle_lookup_question(prompt, st.session_state.df)
                            display_chat_message("assistant", response)
                            st.session_state.messages.append({"role": "assistant", "content": response})
                        else:
                            # Descriptive question about the dataset
                            enhanced_prompt = f"""
                            You are analyzing a CSV dataset. Provide helpful, accurate information about the data.
                            
                            Context: The user has uploaded a CSV file and is asking about its contents.
                            Question: {prompt}
                            
                            Please provide a clear, detailed answer based on the available dataset information.
                            Be specific about column names, data types, and actual values when relevant.
                            """
                            response = st.session_state.query_engine.query(enhanced_prompt).response
                            display_chat_message("assistant", response)
                            st.session_state.messages.append({"role": "assistant", "content": response})
                    else:
                        # Question is not about the dataset - treat as general question
                        response = handle_general_question(prompt)
                        display_chat_message("assistant", response)
                        st.session_state.messages.append({"role": "assistant", "content": response})
                else:
                    # No dataset loaded - treat as general question
                    response = handle_general_question(prompt)
                    display_chat_message("assistant", response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                
            except Exception as e:
                error_msg = f"❌ Sorry, I encountered an error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Sidebar with controls
with st.sidebar:
    st.header("Controls")
    
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    
    if uploaded_file is not None and st.session_state.processed:
        if st.button("Upload New File", use_container_width=True):
            # Reset session state for new file
            for key in ["messages", "vector_index", "query_engine", "df", "db_conn", "processed"]:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()
