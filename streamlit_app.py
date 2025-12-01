import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import pandas as pd
from datetime import datetime
import json

st.set_page_config(page_title="Club Feedback Analysis", page_icon="💬", layout="wide")

# Load your BERT model (same as your finance app)
@st.cache_resource
def load_model():
    model_name = "ProsusAI/finbert"  # or your custom model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    return tokenizer, model

# Initialize session state for storing feedback
if 'feedback_data' not in st.session_state:
    st.session_state.feedback_data = []

# Sentiment analysis function
def analyze_sentiment(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    prediction = torch.argmax(probs).item()
    labels = ["Negative", "Neutral", "Positive"]
    return labels[prediction], probs[0].tolist()

# Main app
st.title("🎯 Club Feedback Analysis System")

# Tabs
tab1, tab2 = st.tabs(["📝 Submit Feedback", "📊 View Analytics"])

with tab1:
    st.header("Share Your Feedback")
    
    category = st.selectbox("Category", 
        ["General", "Events", "Facilities", "Management", "Activities"])
    
    feedback_text = st.text_area("Your feedback", 
        placeholder="Tell us what you think...", height=150)
    
    if st.button("Submit Feedback", type="primary"):
        if feedback_text:
            tokenizer, model = load_model()
            sentiment, probs = analyze_sentiment(feedback_text, tokenizer, model)
            
            # Store feedback
            st.session_state.feedback_data.append({
                'text': feedback_text,
                'category': category,
                'sentiment': sentiment,
                'timestamp': datetime.now().isoformat()
            })
            
            st.success(f"✅ Feedback submitted! Sentiment: {sentiment}")
        else:
            st.warning("Please enter some feedback!")

with tab2:
    st.header("Feedback Analytics")
    
    if st.session_state.feedback_data:
        df = pd.DataFrame(st.session_state.feedback_data)
        
        # Metrics
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Feedback", len(df))
        col2.metric("Positive", len(df[df['sentiment'] == 'Positive']))
        col3.metric("Negative", len(df[df['sentiment'] == 'Negative']))
        
        # Charts
        st.subheader("Sentiment Distribution")
        sentiment_counts = df['sentiment'].value_counts()
        st.bar_chart(sentiment_counts)
        
        st.subheader("Recent Feedback")
        st.dataframe(df[['category', 'sentiment', 'text']].tail(10))
    else:
        st.info("No feedback yet! Switch to the Submit tab to add some.")
