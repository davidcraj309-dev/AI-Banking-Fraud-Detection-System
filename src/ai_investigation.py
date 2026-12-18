import os
import streamlit as st

from openai import OpenAI
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

load_dotenv()


# 1. Load Configuration

def get_config(name, default=None):

    value = os.getenv(name)

    if not value:
        try:
            value = st.secrets.get(name)
        except StreamlitSecretNotFoundError:
            value = None

    return value or default


# 2. Generate Investigation Report

def generate_investigation_report(transaction, threshold):

    # Load OpenAI API Key

    api_key = get_config("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY is missing. "
            "Add it to Streamlit Secrets or your .env file."
        )

    client = OpenAI(api_key=api_key.strip())

    model_name = get_config(
        "OPENAI_MODEL",
        "gpt-4.1-mini"
    )

    threshold = float(threshold)


    # 3. Prompt Engineering

    prompt = f"""
    You are a banking fraud investigation assistant.

    Analyze the following simulated transaction:

    {transaction}

    Model Decision Threshold: {threshold:.2%}

    Generate an investigation report:

    1. Transaction Summary
    2. Risk Assessment
    3. Available Risk Information
    4. Recommended Investigation Actions
    5. Conclusion

    Rules:
    - Use bold headings.
    - Use simple and professional English.
    - Display amounts in Indian Rupees.
    - Use only the provided information.
    - Do not invent transaction details.
    - Do not invent reasons for the model prediction.
    - Mention if information is insufficient.
    - Suspected fraud is not confirmed fraud.
    """


    # 4. Generate AI Report

    response = client.responses.create(
        model=model_name,
        input=prompt,
        store=False
    )


    # 5. Return Generated Report

    return response.output_text