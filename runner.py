import asyncio, json, traceback, gradio as gr
from uuid import uuid4
from langchain_core.messages import HumanMessage
from agent import build_email_debug_graph
from models import PlannerOutput

async def run_planner(sender_filter=None, max_emails=10, repo_path=".", repo_url=None, branch_name="main"):
    graph = await build_email_debug_graph()
    initial_state = {
        "messages": [HumanMessage(content="Process inbox for error emails")],
        "sender_filter": sender_filter or "prashant.bhalsingh2018@gmail.com",
        "max_emails": max_emails,
        "repo_path": repo_path,
        "repo_url": repo_url,
        "branch_name": branch_name,
        "emails": [], "current_email_index": 0, "error_emails": [], "final_output": None
    }
    config = {"configurable": {"thread_id": str(uuid4())}}
    final_state = await graph.ainvoke(initial_state, config)
    if final_state.get("final_output"):
        output = final_state["final_output"]
        return output.model_dump()
    return {"error": "No output produced", "state": final_state}

async def run_planner_gradio(sender_filter, repo_path, max_emails, repo_url, branch_name):
    try:
        return await run_planner(sender_filter, max_emails, repo_path, repo_url, branch_name)
    except Exception as e:
        return {"error": str(e), "traceback": traceback.format_exc()}

def create_gradio_interface():
    with gr.Blocks(theme=gr.themes.Default(primary_hue="sky")) as ui:
        gr.Markdown("# Debug Monitor Agent")
        with gr.Row():
            with gr.Column():
                sender_filter_input = gr.Textbox(label="Error Sender Email", value="prashant.bhalsingh2018@gmail.com")
                max_emails_input = gr.Slider(label="Maximum Emails", minimum=1, maximum=20, value=10, step=1)
            with gr.Column():
                repo_url_input = gr.Textbox(label="Repository URL (optional)", value="https://github.com/mconnect18/mvi-apis.git", placeholder="https://github.com/user/repo.git")
                repo_path_input = gr.Textbox(label="Local Repository Path", value="C:/Users/prash/Desktop/Project/AgenticAI/support_lang_graph/codebase/")
                branch_name_input = gr.Textbox(label="Branch Name", value="main")
        

        run_button = gr.Button("Run Debug Process", variant="primary")
        planner_output = gr.JSON(label="Debug Output")
        run_button.click(
            fn=run_planner_gradio, 
            inputs=[sender_filter_input, repo_path_input, max_emails_input, repo_url_input, branch_name_input], 
            outputs=planner_output)
    return ui

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--no-ui":
        sender_filter = sys.argv[2] if len(sys.argv) > 2 else "prashant.bhalsingh2018@gmail.com"
        repo_path = sys.argv[3] if len(sys.argv) > 3 else "."
        repo_url = sys.argv[4] if len(sys.argv) > 4 else None
        branch_name = sys.argv[5] if len(sys.argv) > 5 else "main"
        results = asyncio.run(run_planner(sender_filter=sender_filter, repo_path=repo_path, repo_url=repo_url, branch_name=branch_name))
        print(json.dumps(results, indent=2))
    else:
        ui = create_gradio_interface()
        ui.launch(inbrowser=True)
