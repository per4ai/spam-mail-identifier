# Process Workflow

This directory contains the BPMN 2.0 process definitions for the Spam Mail Identifier application.

*   `process.bpmn`: The baseline functional process (Spam Check -> Routing -> Analysis).
*   `agent-process.bpmn`: The evolved Multi-Agent System (MAS) architecture.

## Workflow Description (Baseline)

The process models the hybrid classification pipeline implemented in the Python application:

1.  **Email Received**: The process starts when an email content is input into the system.
2.  **Fast Analysis**: The system first runs a Naive Bayes classifier and Named Entity Recognition (NER) to quickly assess the email.
3.  **Spam Check**:
    *   If the email is classified as **Spam**, it is sent to the Spam Folder (End Event).
    *   If the email is **Ham** (Legitimate), it proceeds to routing.
4.  **Department Routing**: The system scans for keywords to route the email to the appropriate department (Finance, HR, Legal, IT, or General Operations).
5.  **Deep Analysis (LLM)**: An LLM (Large Language Model) verifies the decision, providing a summary, reasoning, and confidence score, taking into account the routing context.
6.  **Inbox / Department Folder**: The email is finally delivered to the correct destination with the attached analysis.

## Agentic Process Evolution

The `agent-process.bpmn` file represents the transition to a Multi-Agent System (MAS) with BDI (Belief-Desire-Intention) characteristics.

### Step 1: Agent Identity & Tools
*   **Agent Renaming**: Tasks are now explicitly named as Agents (e.g., "Spam Guard Agent", "Finance Agent").
*   **Tool Integration (MCP)**: The **Finance Agent** connects to an **Invoice Tool (MCP)** task. This represents the agent's ability to call external tools (Model Context Protocol) to validate data (e.g., checking an invoice number against a database) before making a final decision.

### Step 2: Communication & Policies
*   **Inter-Agent Communication**:
    *   A new flow connects the **Finance Agent** to the **Legal Agent** ("Request Review").
    *   This models **Horizontal Collaboration**: Agents don't just report up; they talk to each other. For example, if the Finance Agent sees a suspicious contract clause, it can autonomously request a risk assessment from the Legal Agent using a structured protocol (like FIPA-ACL payload in JSON).
*   **Organization Policies (Shared Knowledge)**:
    *   A **Data Store** named "Org Policies & Vision" has been added.
    *   Agents (Finance, Legal, IT) have **Data Input Associations** reading from this store.
    *   This represents the "Constitution" or "System Prompt" of the organization. It ensures all agents align their BDI desires with the company's high-level vision (e.g., "Prioritize Security", "Ensure GDPR Compliance").

### Future Steps:
*   Expand Tool/MCP usage to other agents (e.g., HR Agent checking Candidate DB).
*   Refine the BDI loop visualization (possibly using SubProcesses).
