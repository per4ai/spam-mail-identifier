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
                f"Routing: {routing_dept} (Keywords: {', '.join(routing_keywords) if routing_keywords else 'None'})\n"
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

def load_dataset_stats():
    freq_plot, wc_img, entity_plot = nb_classifier.get_dataset_stats()
    if freq_plot is None:
        return None, None, None
    return freq_plot, wc_img, entity_plot

def load_routing_stats():
    routing_df, rules_df, dept_fig, routing_fig, sent_fig, dept_dfs = nb_classifier.get_routing_stats()
    if routing_df.empty:
        return pd.DataFrame(), pd.DataFrame(), None, None, None, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    
    # Helper to format label
    def format_label(dept_name, df, email):
        count = len(df)
        return f"{dept_name} ({count} emails) - {email}"

    # Define mock emails
    emails = {
        "Finance": "finance@internal.com",
        "HR": "hr@internal.com",
        "Legal": "legal@internal.com",
        "IT": "it-support@internal.com",
        "General Operations": "operations@internal.com"
    }

    # Get dataframes
    df_finance = dept_dfs.get("Finance", pd.DataFrame())
    df_hr = dept_dfs.get("HR", pd.DataFrame())
    df_legal = dept_dfs.get("Legal", pd.DataFrame())
    df_it = dept_dfs.get("IT", pd.DataFrame())
    df_general = dept_dfs.get("General Operations", pd.DataFrame())

    # Create Summary Table
    summary_data = []
    for dept, email in emails.items():
        count = len(dept_dfs.get(dept, pd.DataFrame()))
        summary_data.append({"Department": dept, "Count": count, "Destination Email": email})
    summary_df = pd.DataFrame(summary_data)

    # Return main stats + individual dataframes with updated labels
    return (
        summary_df, # New Summary Table
        routing_df, rules_df, dept_fig, routing_fig, sent_fig,
        gr.Dataframe(value=df_finance, label=format_label("Finance", df_finance, emails["Finance"])),
        gr.Dataframe(value=df_hr, label=format_label("HR", df_hr, emails["HR"])),
        gr.Dataframe(value=df_legal, label=format_label("Legal", df_legal, emails["Legal"])),
        gr.Dataframe(value=df_it, label=format_label("IT", df_it, emails["IT"])),
        gr.Dataframe(value=df_general, label=format_label("General Operations", df_general, emails["General Operations"]))
    )

def use_example(evt: gr.SelectData):
    # Returns the text of the cell clicked in the dataframe
    return evt.value

def select_routing_email(df, evt: gr.SelectData):
    # evt.index is [row, col]
    row_idx = evt.index[0]
    # Get text from first column (Email Snippet)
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
    if tab_name == "Dataset Source" or tab_name == "tab_source":
        return "src/blue_agent.jpg"
    elif tab_name == "Analyze Email" or tab_name == "tab_analysis":
        return "src/blue_spam_agent.jpeg"
    elif tab_name == "Model Diagnostics" or tab_name == "tab_diagnostics":
        return "src/red_mini_agent.jpg"
    elif tab_name == "Dataset Insights" or tab_name == "tab_dataset":
        return "src/blue_agent.jpg"
    elif tab_name == "Department Routing" or tab_name == "tab_routing":
        return "src/blue_agent.jpg"
    elif tab_name == "About the App" or tab_name == "tab_about":
        return "src/blue_spam_agent.jpeg"
    
    # Default fallback
    return "src/blue_spam_agent.jpeg"

def update_about_text():
    stats = nb_classifier.get_dataset_summary()
    return f"""
    ### App Structure & Functions
    The application is organized into specific tabs, each serving a distinct purpose in the spam identification pipeline:

    *   **Dataset Source**: Select and load different datasets to train the model.
    *   **Analyze Email**: The core interface for the Hybrid Classification system.
        *   *Fast Model*: Uses **Naive Bayes** (Traditional ML) for instant prediction and **Spacy** for Named Entity Recognition (NER).
        *   *Deep Analysis*: Leverages **Generative LLMs** (via Ollama or Groq) for nuanced reasoning and explanation.
    *   **Model Diagnostics**: Evaluates the performance of the Traditional ML model.
        *   Displays confusion matrices and performance metrics (Accuracy, Precision, Recall, F1).
        *   Allows analysis of False Positives and False Negatives.
        *   **Dataset Split ({stats.get('filename', 'N/A')})**:
            *   Total Dataset: {stats.get('total', 'N/A')} emails
            *   Training Set (80%): {stats.get('train', 'N/A')} emails
            *   Test Set (20%): {stats.get('test', 'N/A')} emails (Used for metrics)
    *   **Dataset Insights**: Provides global dataset analytics.
        *   *Visualizations*: Word clouds, token frequency, and entity distribution.
    *   **Department Routing**: Focuses on the business logic for legitimate (Ham) emails.
        *   *Scope*: Analyzes all {stats.get('ham', 'N/A')} legitimate (Ham) emails in the entire dataset (Train + Test).
        *   *Semantic Classification*: Routes emails into categories (Finance, HR, IT, etc.) and analyzes Sentiment.
        *   *Quality Metrics*: Analyzes lexical diversity and sentiment per department.

    ### Libraries & Frameworks Implemented
    *   **Data Preprocessing**: `nltk` is actively used for tokenization and stopword removal, alongside standard string manipulation.
    *   **Classification Methods**:
        *   *Traditional ML*: `scikit-learn` (MultinomialNB).
        *   *Generative LLM*: Integration with local **Ollama** models or **Groq** API.
    *   **Semantic Analysis**:
        *   *Routing*: Keyword-based categorization logic.
        *   *Sentiment*: `nltk.sentiment` (VADER).
    *   **Named Entity Recognition (NER)**: `spacy` (`en_core_web_sm`) is used to identify entities like Organizations and Persons.
    *   **User Interface**: Built with `gradio`.

    ### Evaluation Criteria & References
    The interpretation of model performance is based on standard Machine Learning practices for classification, specifically tailored to the **Cost of Errors** in spam detection.

    *   **Precision is Priority**: In spam filtering, a False Positive (marking legitimate mail as spam) is considered more detrimental than a False Negative.
        *   *Reference*: Jurafsky, D., & Martin, J. H. (2024). *Speech and Language Processing*. (Precision is often favored over recall in spam filtering to avoid user frustration).
    *   **The Accuracy Paradox**: High accuracy can be misleading in imbalanced datasets (e.g., where 90% of mail is legitimate).
        *   *Reference*: Provost, F., & Fawcett, T. (2013). *Data Science for Business*.
    *   **F1-Score**: Used as the primary balanced metric (Harmonic Mean) to ensure the model doesn't just guess the most common class.

    ### Project Goals & Challenges
    *   **Challenge 1: Try and choose datasets and suitable LLMs.**
        We successfully integrated a standard spam dataset (Enron/SMS) and implemented a dynamic loader to switch datasets on the fly. We compared a lightweight Naive Bayes model for speed against powerful Generative LLMs (Llama 3, Mistral via Ollama/Groq) for deep reasoning, establishing a hybrid architecture that balances efficiency and intelligence.
    *   **Challenge 2: Get experiences and insights from chosen methods and validations.**
        We learned that while Naive Bayes is incredibly fast and effective (98% precision), it lacks context. By validating with confusion matrices and F1-scores, we identified that "False Positives" are the critical failure mode. We gained insight into how LLMs can reduce these errors by understanding semantic context (e.g., recognizing a legitimate "invoice" vs. a "phishing attempt").
    *   **Challenge 3: Presentation of results and conclusions.**
        We built a comprehensive Gradio dashboard that visualizes complex data through interactive confusion matrices, word clouds, and token frequency plots. The "Department Routing" tab demonstrates how raw data can be transformed into actionable business intelligence, presenting clear summaries and detailed drill-downs for stakeholders.
    *   **Challenge 4: Discuss real solutions for use.**
        We simulated a real-world corporate environment by implementing "Department Routing" (Finance, HR, Legal) and "Named Entity Recognition" (NER). This moved the project beyond simple binary classification to a functional prototype that could automatically triage emails, route them to the correct teams, and flag compliance issues (like GDPR) in real-time.
    """

def load_and_refresh(filename):
    """
    Master function to load a new dataset, retrain, and refresh all UI components.
    """
    status = nb_classifier.load_data(f"data/{filename}")
    
    # Get new data from all loaders
    diag_stats, diag_cm, diag_fp, diag_fn, diag_interp = load_diagnostics()
    ds_freq, ds_wc, ds_entity = load_dataset_stats()
    (
        rt_summary, rt_main, rt_rules, rt_dept_plot, rt_routing_plot, rt_sent_plot,
        rt_fin_df, rt_hr_df, rt_legal_df, rt_it_df, rt_gen_df
    ) = load_routing_stats()
    about_text = update_about_text()
    
    # Return a flat list of all the values needed for the UI
    return [
        status,
        diag_stats, diag_cm, diag_fp, diag_fn, diag_interp,
        ds_freq, ds_wc, ds_entity,
        rt_summary, rt_main, rt_rules, rt_dept_plot, rt_routing_plot, rt_sent_plot,
        rt_fin_df, rt_hr_df, rt_legal_df, rt_it_df, rt_gen_df,
        about_text
    ]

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
    
    /* Top-align text in dataframe cells */
    tbody td {
        vertical-align: top !important;
    }
    """

    # Get list of available datasets
    datasets = [f for f in os.listdir('data') if f.endswith('.csv')]
    default_dataset = 'emails.csv' if 'emails.csv' in datasets else datasets[0]

    # Removed theme from Blocks constructor
    with gr.Blocks(title="Spam Mail Identifier", css=custom_css, theme=gr.themes.Monochrome()) as iface:
        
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
            # TAB 1: Dataset Source
            with gr.TabItem("Dataset Source", id="tab_source"):
                
                # Hero Image Section
                with gr.Row():
                    with gr.Column(scale=1):
                        pass # Spacer
                    with gr.Column(scale=2):
                        gr.Image(value="src/blue_spam_agent.jpeg", show_label=False, container=False, height=300, interactive=False)
                    with gr.Column(scale=1):
                        pass # Spacer

                gr.Markdown("### Select Dataset")
                gr.Markdown("Choose a CSV file from the `data/` folder to train the model. The file must contain `text` and `spam` columns.")
                
                with gr.Row():
                    dataset_dropdown = gr.Dropdown(choices=datasets, value=default_dataset, label="Available Datasets")
                    load_btn = gr.Button("Load & Retrain Model", variant="primary")
                
                status_text = gr.Markdown()

            # TAB 2: Main Analysis Interface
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
                ).then(
                    # Clear the chatbot UI component
                    fn=lambda: [],
                    inputs=None,
                    outputs=[chatbot.chatbot]
                )

            # TAB 3: Diagnostics & Hard Examples
            with gr.TabItem("Model Diagnostics", id="tab_diagnostics"):
                gr.Markdown("### Performance on Test Set")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        stats_output = gr.Textbox(label="Evaluation Metrics", lines=12)
                        # Added Interpretation Markdown
                        interpretation_output = gr.Markdown()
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
                
                # Allow clicking a row to copy text to the main input
                fp_output.select(fn=use_example, inputs=None, outputs=input_text)
                fn_output.select(fn=use_example, inputs=None, outputs=input_text)

            # TAB 4: Dataset Insights (Global Stats)
            with gr.TabItem("Dataset Insights", id="tab_dataset"):
                gr.Markdown("### Global Dataset Statistics")
                
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### Most Common Tokens (Top 50)")
                        freq_output = gr.Plot(label="Token Frequency")
                    
                    with gr.Column():
                        gr.Markdown("#### Named Entity Distribution (Sampled)")
                        entity_stats_output = gr.Plot(label="Entity Types Found")

                gr.Markdown("#### Word Cloud")
                wc_output = gr.Image(label="Word Cloud")
                
            # TAB 5: Department Routing (Business Logic)
            with gr.TabItem("Department Routing", id="tab_routing"):
                gr.Markdown("### Ham Email Routing & Quality Analysis")
                
                # New Summary Table
                summary_output = gr.Dataframe(label="Routing Summary", interactive=False)
                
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

                gr.Markdown("#### Routed Emails by Department")
                
                # Accordion for separate department tables
                with gr.Accordion("Finance Emails", open=False):
                    finance_output = gr.Dataframe(headers=["Email Preview", "Lexical Diversity", "Word Count", "Sentiment"], wrap=True)
                with gr.Accordion("HR Emails", open=False):
                    hr_output = gr.Dataframe(headers=["Email Preview", "Lexical Diversity", "Word Count", "Sentiment"], wrap=True)
                with gr.Accordion("Legal Emails", open=False):
                    legal_output = gr.Dataframe(headers=["Email Preview", "Lexical Diversity", "Word Count", "Sentiment"], wrap=True)
                with gr.Accordion("IT Emails", open=False):
                    it_output = gr.Dataframe(headers=["Email Preview", "Lexical Diversity", "Word Count", "Sentiment"], wrap=True)
                with gr.Accordion("General Operations (Unrouted)", open=False):
                    general_output = gr.Dataframe(headers=["Email Preview", "Lexical Diversity", "Word Count", "Sentiment"], wrap=True)
                
                # Hidden output for the main routing view (kept for backward compatibility if needed, or just remove)
                routing_output = gr.Dataframe(visible=False)
                
                # Wire up selection events for all new tables
                finance_output.select(fn=select_routing_email, inputs=[finance_output], outputs=[input_text, app_tabs])
                hr_output.select(fn=select_routing_email, inputs=[hr_output], outputs=[input_text, app_tabs])
                legal_output.select(fn=select_routing_email, inputs=[legal_output], outputs=[input_text, app_tabs])
                it_output.select(fn=select_routing_email, inputs=[it_output], outputs=[input_text, app_tabs])
                general_output.select(fn=select_routing_email, inputs=[general_output], outputs=[input_text, app_tabs])

            # TAB 6: About the App
            with gr.TabItem("About the App", id="tab_about"):
                about_md = gr.Markdown()

        # --- DYNAMIC HEADER LOGIC ---
        # When a tab is selected, update the header image
        app_tabs.select(
            fn=update_header_image,
            inputs=None,
            outputs=header_image
        )

        # --- EVENT HANDLING for DYNAMIC DATA ---
        
        # Define all outputs for the master refresh function
        all_outputs = [
            status_text,
            stats_output, cm_plot, fp_output, fn_output, interpretation_output,
            freq_output, wc_output, entity_stats_output,
            summary_output, routing_output, rules_output, dept_plot, routing_plot, sent_plot,
            finance_output, hr_output, legal_output, it_output, general_output,
            about_md
        ]
        
        # Trigger on button click
        load_btn.click(
            fn=load_and_refresh,
            inputs=[dataset_dropdown],
            outputs=all_outputs
        )
        
        # Trigger on initial app load
        iface.load(
            fn=load_and_refresh,
            inputs=[dataset_dropdown],
            outputs=all_outputs
        )

    # Moved theme parameter here
    # Use share=True to create a public link (commented out for local-only)
    iface.launch(theme=gr.themes.Monochrome()) #, share=True)

if __name__ == '__main__':
    main()
