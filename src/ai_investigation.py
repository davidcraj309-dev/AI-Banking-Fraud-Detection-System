import os
import streamlit as st

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


def generate_investigation_report(transaction, threshold):

    # Step 1: Load API Key

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        api_key = st.secrets.get("OPENAI_API_KEY")

    if not api_key:
        raise ValueError("OpenAI API key is missing.")

    client = OpenAI(api_key=api_key)


    # Step 2: Prompt Engineering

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


    # Step 3: Generate AI Report

    response = client.responses.create(
        model=os.getenv("OPENAI_MODEL") or "gpt-4.1-mini",
        input=prompt,
        store=False
    )


    # Step 4: Return Generated Report

    return response.output_text