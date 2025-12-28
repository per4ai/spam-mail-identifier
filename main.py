import gradio as gr
import pandas as pd
from classifier import SpamClassifier
from llm_classifier import LLMClassifier
import os

# Initialize classifiers
# Ensure data/emails.csv exists before running
nb_classifier = SpamClassifier()
# Default to local, but can be switched in UI
llm_classifier = LLMClassifier()

def run_fast_analysis(text):
    # 1. Fast Prediction (Naive Bayes) + NER + Sentiment
    nb_result_text, entities, sentiment = nb_classifier.predict(text)
    
    # Format NER output
    ner_output = "Detected Entities:\n"
    if entities:
        for label, values in entities.items():
            ner_output += f"- {label}: {', '.join(values)}\n"
    else:
        ner_output += "None found."
        
    # Format Sentiment output
    sentiment_output = (
        f"Sentiment: {sentiment['label']} (Score: {sentiment['score']:.2f})\n"
        f"Details: {sentiment['details']}"
    )
    
    nb_final_output = f"Prediction: {nb_result_text}\n\n{ner_output}\n\n{sentiment_output}"
    
    # Return output for NB box, entities for state, and a loading message for LLM box
    return nb_final_output, entities, "Analyzing..."

def run_deep_analysis(text, model_name, provider, use_llm, entities):
    llm_output = "LLM Analysis Skipped"
    chat_history = []
    
    # 2. Deep Analysis (LLM) - Optional
    if use_llm:
        # Update model configuration
        llm_classifier.model_name = model_name
        llm_classifier.provider = provider
        
        # Determine routing information (heuristic)
        routing_dept, routing_keywords = nb_classifier.route_email(text)
        
        # Pass entities AND routing info to LLM for better context awareness
        analysis = llm_classifier.analyze_email(text, entities, routing_dept, routing_keywords)
        
        # Format the output nicely
        if analysis.get("classification") == "Error":
            llm_output = f"Error: {analysis.get('reasoning')}"
            chat_history.append({"role": "assistant", "content": llm_output})
        else:
            metrics = analysis.get("metrics", {})
            llm_output = (
                f"Decision: {analysis.get('classification')}\n"
                f"Confidence: {analysis.get('confidence')}\n"
                f"Summary: {analysis.get('summary', 'N/A')}\n"
                f"Reasoning: {analysis.get('reasoning')}\n\n"
                f"--- Message Quality ---\n"
                f"Lexical Diversity: {metrics.get('lexical_diversity', 'N/A')} (Higher = Richer Vocabulary)\n"
                f"Word Count: {metrics.get('word_count', 'N/A')}"
            )
            
            # Initialize chat history for follow-up
            chat_history = [
                {"role": "system", "content": "You are an expert cybersecurity analyst explaining your previous decision."},
                {"role": "user", "content": f"Analyze this email: {text}"},
                {"role": "assistant", "content": f"I have analyzed the email. My decision is {analysis.get('classification')} because {analysis.get('reasoning')}"}
            ]
            
    return llm_output, chat_history

def chat_response(message, history, model_name, provider, chat_context, email_content):
    llm_classifier.model_name = model_name
    llm_classifier.provider = provider
    
    messages = []
    
    # 1. Establish Context (System + Email + Initial Analysis)
    if chat_context:
        # Best case: We have the full context from the analysis step
        messages = list(chat_context)
    elif email_content:
        # Fallback: Reconstruct context from the text box
        messages.append({"role": "system", "content": "You are an expert cybersecurity analyst."})
        messages.append({"role": "user", "content": f"Analyze this email: {email_content}"})
    else:
        # Worst case: No context. Just a system prompt.
        messages.append({"role": "system", "content": "You are an expert cybersecurity analyst."})

    # 2. Append Conversation History
    # Handle both 'messages' (list of dicts) and 'tuples' (list of lists) formats
    if history and isinstance(history[0], dict):
        # Messages format (New Gradio)
        start_index = 0
        if chat_context:
            # Avoid duplicating the initial analysis if it's already in context
            if (chat_context[-1].get('content') == history[0].get('content')):
                start_index = 1
        for i in range(start_index, len(history)):
            messages.append(history[i])
    else:
        # Tuples format (Legacy)
        has_initial_response = (len(messages) >= 3 and messages[2]['role'] == 'assistant')
        for user_msg, bot_msg in history:
            if user_msg is None:
                if not has_initial_response:
                    # Ensure content is a string to prevent 400 errors
                    messages.append({"role": "assistant", "content": str(bot_msg)})
                    has_initial_response = True
            else:
                messages.append({"role": "user", "content": str(user_msg)})
                messages.append({"role": "assistant", "content": str(bot_msg)})
    
    messages.append({"role": "user", "content": message})
    
    response = llm_classifier.chat(messages)
    return response

def load_diagnostics():
    return nb_classifier.get_diagnostics()

def load_monitoring():
    freq_plot, wc_img, routing_df, entity_plot, rules_df, dept_fig, routing_fig, sent_fig = nb_classifier.get_global_stats()
    if freq_plot is None:
        # Return empty/placeholder values if model isn't trained
        return None, None, pd.DataFrame({"Status": ["Model not trained"]}), None, pd.DataFrame(), None, None, None
    return freq_plot, wc_img, routing_df, entity_plot, rules_df, dept_fig, routing_fig, sent_fig

def use_example(evt: gr.SelectData):
    # Returns the text of the cell clicked in the dataframe
    return evt.value

def select_routing_email(df, evt: gr.SelectData):
    # evt.index is [row, col]
    row_idx = evt.index[0]
    # Get text from first column (Email Snippet) - which is now 'text' (hidden) or 'Summary Preview'
    # The dataframe passed here is the one displayed.
    # If we display 'Summary Preview' as the second column (index 1), we need to be careful.
    # But wait, the dataframe in `load_monitoring` returns:
    # ['text', 'Summary Preview', 'Suggested Department', ...]
    # So column 0 is still the full text.
    text = df.iloc[row_idx, 0]
    return text, gr.Tabs(selected="tab_analysis")

def update_model_choices(provider):
    if provider == "groq":
        # Updated to latest Groq models
        return gr.Dropdown(choices=[
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant", 
            "llama3-70b-8192", 
            "mixtral-8x7b-32768", 
            "gemma2-9b-it"
        ], value="llama-3.1-8b-instant")
    else:
        return gr.Dropdown(choices=["llama3.1","llama3.2", "mistral", "phi3", "gemma3:1b", "gemma3:4b"], value="gemma3:4b")

def update_header_image(evt: gr.SelectData):
    """
    Updates the header image based on the selected tab.
    """
    # evt.value returns the label of the selected tab
    tab_name = evt.value
    print(f"Tab selected: {tab_name}") # Debug print
    
    # Check for both Label and ID to be safe
    if tab_name == "Analyze Email" or tab_name == "tab_analysis":
        return "src/blue_spam_agent.jpeg"
    elif tab_name == "Model Diagnostics" or tab_name == "tab_diagnostics":
        return "src/red_mini_agent.jpg"
    elif tab_name == "Monitoring & Insights" or tab_name == "tab_monitoring":
        return "src/blue_agent.jpg"
    
    # Default fallback
    return "src/blue_spam_agent.jpeg"

def main():
    # CSS to hide the download/share buttons on images
    # Targeting the specific buttons within the image container
    custom_css = """
    .image-container button[aria-label="Download"], 
    .image-container button[aria-label="Share"],
    .image-container .download-button,
    .image-container .share-button {
        display: none !important;
    }
    /* Generic catch-all for image tool buttons if specific classes fail */
    .gradio-image button {
        display: none !important;
    }
    """

    # Removed theme from Blocks constructor
    with gr.Blocks(title="Spam Mail Identifier", css=custom_css) as iface:
        
        # --- GLOBAL HEADER (Dynamic) ---
        with gr.Row(equal_height=True):
            with gr.Column(scale=4):
                # Right-aligned text with top margin to push it down
                gr.HTML("""
                    <div style="text-align: right; margin-top: 40px; padding-right: 20px;">
                        <h3 style="margin-bottom: 0;">Hybrid Spam Mail Identifier</h3>
                        <p style="margin-top: 5px;">Compare traditional Machine Learning (Naive Bayes) with a Local LLM or Cloud API.</p>
                    </div>
                """)
            with gr.Column(scale=1, min_width=120):
                # Dynamic Header Image - Initialized with default
                header_image = gr.Image(value="src/blue_spam_agent.jpeg", show_label=False, container=False, height=113, width=113, interactive=False)
        
        gr.Markdown("---") # Main Breakline

        # State to hold chat history for the LLM context
        chat_state = gr.State([])
        # State to hold entities for passing between fast and deep analysis
        entities_state = gr.State({})

        with gr.Tabs() as app_tabs:
            # TAB 1: Main Analysis Interface
            with gr.TabItem("Analyze Email", id="tab_analysis"):
                with gr.Row():
                    with gr.Column(scale=1):
                        input_text = gr.Textbox(
                            lines=10, 
                            placeholder="Enter email content here...", 
                            label="Email Content"
                        )
                        
                        with gr.Row():
                            use_llm_checkbox = gr.Checkbox(label="Use LLM Analysis", value=True)
                            provider_radio = gr.Radio(choices=["local", "groq"], value="local", label="LLM Provider")
                            
                        model_dropdown = gr.Dropdown(
                            choices=["llama3.1","llama3.2", "mistral", "phi3", "gemma3:1b", "gemma3:4b"],
                            value="gemma3:4b",
                            label="Model Selection"
                        )
                        
                        submit_btn = gr.Button("Analyze Email", variant="primary")
                        # Added max_lines to enable scrolling
                        nb_output = gr.Textbox(label="Fast Model (Naive Bayes) & NER", lines=5, max_lines=10)
                        llm_output = gr.Textbox(label="Deep Analysis (LLM)", lines=5, max_lines=15)

                    with gr.Column(scale=1):
                        gr.Markdown("### Ask the LLM 'Why?'")
                        chatbot = gr.ChatInterface(
                            fn=chat_response,
                            additional_inputs=[model_dropdown, provider_radio, chat_state, input_text],
                            title="Investigator Chat",
                            description="Ask follow-up questions about the analysis.",
                        )
                
                # Examples
                gr.Examples(
                    examples=[
                        ["Subject: meeting. Hi, let's meet tomorrow at 10am."],
                        ["Subject: YOU HAVE WON A LOTTERY! CLICK HERE TO CLAIM PRIZE!"],
                        ["Dear user, your account security has been compromised. Please click this link to reset your password immediately."]
                    ],
                    inputs=[input_text]
                )

                # Event listeners
                
                # Update model dropdown when provider changes
                provider_radio.change(
                    fn=update_model_choices,
                    inputs=[provider_radio],
                    outputs=[model_dropdown]
                )

                # When analyze is clicked, we first run fast analysis, then deep analysis
                submit_btn.click(
                    fn=run_fast_analysis,
                    inputs=[input_text],
                    outputs=[nb_output, entities_state, llm_output]
                ).then(
                    fn=run_deep_analysis,
                    inputs=[input_text, model_dropdown, provider_radio, use_llm_checkbox, entities_state],
                    outputs=[llm_output, chat_state]
                ).then(
                    # Then we inject the initial analysis into the chatbot history
                    fn=lambda x: [{"role": "assistant", "content": x[-1]['content']}] if x else [],
                    inputs=[chat_state],
                    outputs=[chatbot.chatbot]
                )

            # TAB 2: Diagnostics & Hard Examples
            with gr.TabItem("Model Diagnostics", id="tab_diagnostics"):
                gr.Markdown("### Performance on Test Set")
                refresh_btn = gr.Button("Refresh Diagnostics", variant="primary")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        stats_output = gr.Textbox(label="Evaluation Metrics", lines=8)
                    with gr.Column(scale=1):
                        cm_plot = gr.Plot(label="Confusion Matrix Heatmap")
                
                with gr.Row():
                    fp_output = gr.Dataframe(
                        label="False Positives (Ham marked as Spam) - Click text to test", 
                        headers=["text"], 
                        interactive=False,
                        wrap=True
                    )
                    fn_output = gr.Dataframe(
                        label="False Negatives (Spam marked as Ham) - Click text to test", 
                        headers=["text"], 
                        interactive=False,
                        wrap=True
                    )
                
                # Load diagnostics on click
                refresh_btn.click(fn=load_diagnostics, inputs=None, outputs=[stats_output, cm_plot, fp_output, fn_output])
                
                # Allow clicking a row to copy text to the main input
                fp_output.select(fn=use_example, inputs=None, outputs=input_text)
                fn_output.select(fn=use_example, inputs=None, outputs=input_text)

            # TAB 3: Monitoring & Insights
            with gr.TabItem("Monitoring & Insights", id="tab_monitoring"):
                gr.Markdown("### Global Dataset Insights & Routing")
                monitor_btn = gr.Button("Generate Insights", variant="primary")
                
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### Most Common Tokens (Top 50)")
                        # Changed from Label to Plot
                        freq_output = gr.Plot(label="Token Frequency")
                    
                    with gr.Column():
                        gr.Markdown("#### Named Entity Distribution (Sampled)")
                        # Changed from Label to Plot
                        entity_stats_output = gr.Plot(label="Entity Types Found")

                gr.Markdown("#### Word Cloud")
                wc_output = gr.Image(label="Word Cloud")
                
                gr.Markdown("#### Ham Email Routing Criteria")
                rules_output = gr.Dataframe(label="Routing Rules", interactive=False, wrap=True)
                
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### Departmental Quality Overview")
                        dept_plot = gr.Plot(label="Language Complexity by Department")
                    with gr.Column():
                        gr.Markdown("#### Routing Distribution")
                        routing_plot = gr.Plot(label="Emails per Department")
                
                gr.Markdown("#### Sentiment Analysis by Department")
                sent_plot = gr.Plot(label="Average Sentiment Score")

                gr.Markdown("#### Routed Emails (Click to Analyze)")
                routing_output = gr.Dataframe(headers=["Email Snippet", "Summary Preview", "Suggested Department", "Lexical Diversity", "Word Count", "Sentiment Label", "Sentiment Score"], wrap=True)
                
                monitor_btn.click(
                    fn=load_monitoring,
                    inputs=None,
                    outputs=[freq_output, wc_output, routing_output, entity_stats_output, rules_output, dept_plot, routing_plot, sent_plot]
                )
                
                # When clicking a routed email, switch to analysis tab and populate text
                routing_output.select(
                    fn=select_routing_email,
                    inputs=[routing_output],
                    outputs=[input_text, app_tabs]
                )

        # --- DYNAMIC HEADER LOGIC ---
        # When a tab is selected, update the header image
        app_tabs.select(
            fn=update_header_image,
            inputs=None,
            outputs=header_image
        )

    # Moved theme parameter here
    # Use share=True to create a public link (commented out for local-only)
    iface.launch(theme=gr.themes.Soft()) #, share=True)

if __name__ == '__main__':
    main()
