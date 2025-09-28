import os
import re
import imaplib
import email
import traceback
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.tools import tool
from models import AlertResult, DebugResult
from git import Repo, GitCommandError    
import tempfile
import shutil
# Load env
load_dotenv()

@tool
def fetch_emails(sender_filter: str = "prashant.bhalsingh2018@gmail.com", max_emails: int = 5) -> List[Dict[str, Any]]:
    """Fetch unread emails from inbox filtered by sender."""
    IMAP_SERVER = "imap.gmail.com"
    EMAIL_ACCOUNT = os.getenv("EMAIL_ACCOUNT", "ramsingh.bhalsingh@gmail.com")
    PASSWORD = os.getenv("GOOGLE_EMAIL_APP_PSWD")
    try:
        mail = imaplib.IMAP4_SSL(IMAP_SERVER)
        mail.login(EMAIL_ACCOUNT, PASSWORD)
        mail.select("inbox")
        status, data = mail.search(None, f'UNSEEN FROM "{sender_filter}"')
        email_ids = data[0].split()[:max_emails]
        messages = []

        for eid in email_ids:
            status, msg_data = mail.fetch(eid, "(RFC822)")
            raw = msg_data[0][1]
            msg = email.message_from_bytes(raw)

            body = ""
            if msg.is_multipart():
                for part in msg.walk():
                    if part.get_content_type() == "text/plain":
                        body = part.get_payload(decode=True).decode()
                        break
            else:
                body = msg.get_payload(decode=True).decode()

            messages.append({
                "subject": msg.get("subject"),
                "from_email": msg.get("from"),
                "to_email": msg.get("to"),
                "body": body
            })

        mail.close()
        mail.logout()
        return messages
    except Exception:
        traceback.print_exc()
        return []

@tool
def classify_email(subject: str, body: str) -> Dict[str, Any]:
    """Classify email as error/non-error and extract error details if applicable."""
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an AI agent monitoring system alert emails.
                    Decide if this is an ERROR email. If yes, extract:
                    - Error type
                    - Severity (Low, Medium, High, Critical)
                    - Error message

                    CRITICAL RULE - Put First 100 lines of body in Error Message 

                    If not an error, set:
                    - isError=false
                    - errorType=null
                    - severity=null
                    - errorMessage=null

                    Always return a valid JSON object matching the AlertResult schema."""),
        ("human", "Subject: {subject}\nBody: {body}")
    ])
    parser = PydanticOutputParser(pydantic_object=AlertResult)
    chain = prompt | llm | parser
    result = chain.invoke({"subject": subject, "body": body})
    return result.model_dump()

@tool
def gather_code_context(repo_path: str, trace: str) -> str:
    """Extract code context from stack trace locations."""
    radius = 10
    context = ""
    locations = []

    py_pattern = r'File "(.+?)", line (\d+)'
    for path, line in re.findall(py_pattern, trace):
        locations.append(("python", path, int(line)))

    java_pattern = r'at\s+([\w.$]+)\([A-Za-z0-9_]+\.java:(\d+)\)'
    for full_method, line in re.findall(java_pattern, trace):
        package_class = full_method.rsplit(".", 1)[0] if "." in full_method else full_method
        if package_class.startswith("com.mvi"):
            class_name = package_class.rsplit(".", 1)[1]
            file_name = f"{class_name}.java"
            locations.append(("java", (package_class, file_name), int(line)))

    for kind, info, line in locations:
        if kind == "python":
            full_path = os.path.join(repo_path, info)
        else:
            package_class, file_name = info
            package_path = package_class.rsplit(".", 1)[0].replace(".", os.sep)
            full_path = os.path.join(repo_path, "src", "main", "java", package_path, file_name)

        if os.path.exists(full_path):
            with open(full_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            start, end = max(0, line - radius - 1), min(len(lines), line + radius)
            context += f"\n# {full_path} (around line {line})\n{''.join(lines[start:end])}"
        else:
            context += f"[File not found: {full_path}]\n"
    return context

@tool
def debug_code(error_msg: str, code_context: str) -> Dict[str, Any]:
    """Analyze error with code context and provide debugging suggestions."""
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    prompt = ChatPromptTemplate.from_messages([
    ("system", f"""You are a helpful debugging assistant.
    
    Given an error message and a snippet of code, you must analyze the issue and provide a solution. 
    Your response MUST be a single JSON object with the following structure:
    "errorMessage" : Input error_msg
    "codeContext" : Input code context
    "likelyCause": "A clear, concise explanation of the root cause of the error.",
    "suggestedFix": "A step-by-step or clear description of the suggested fix for the code.",
    "additionalNotes": "Any additional relevant notes or best practices related to the issue."
        
    Always return a valid JSON object matching DebugResult.
    """),
    ("human", "Error Message:\n{error_msg}\n\nCode Context:\n{code_context}")
])
    parser = PydanticOutputParser(pydantic_object=DebugResult)
    chain = prompt | llm | parser
    result = chain.invoke({"error_msg": error_msg, "code_context": code_context})
    return result.model_dump()


# In tools.py (Add the following function)
import os
from git import Repo # pip install GitPython
from langchain_core.tools import tool
from urllib.parse import urlparse, urlunparse

# --- (Existing imports and other tools) ---

# In tools.py (Update or replace the previous clone tool)
import os
from git import Repo, GitCommandError
from langchain_core.tools import tool

def _construct_authenticated_url(repo_url: str, auth_token: str) -> str:
    """
    Construct an authenticated Git URL using the provided token.
    
    Args:
        repo_url: Original repository URL
        auth_token: Authentication token
    
    Returns:
        Authenticated URL for cloning/pulling
    """
    parsed = urlparse(repo_url)
    
    # Handle different URL formats
    if parsed.netloc == 'github.com':
        # For GitHub, use token authentication
        # Format: https://token@github.com/user/repo.git
        authenticated_netloc = f"{auth_token}@github.com"
        authenticated_url = urlunparse((
            parsed.scheme,
            authenticated_netloc,
            parsed.path,
            parsed.params,
            parsed.query,
            parsed.fragment
        ))
    elif 'gitlab' in parsed.netloc:
        # For GitLab, use token authentication
        # Format: https://oauth2:token@gitlab.com/user/repo.git
        authenticated_netloc = f"oauth2:{auth_token}@{parsed.netloc}"
        authenticated_url = urlunparse((
            parsed.scheme,
            authenticated_netloc,
            parsed.path,
            parsed.params,
            parsed.query,
            parsed.fragment
        ))
    elif 'bitbucket' in parsed.netloc:
        # For Bitbucket, use app password authentication
        # Format: https://token@bitbucket.org/user/repo.git
        authenticated_netloc = f"{auth_token}@{parsed.netloc}"
        authenticated_url = urlunparse((
            parsed.scheme,
            authenticated_netloc,
            parsed.path,
            parsed.params,
            parsed.query,
            parsed.fragment
        ))
    else:
        # For other Git providers, try the generic token format
        authenticated_netloc = f"{auth_token}@{parsed.netloc}"
        authenticated_url = urlunparse((
            parsed.scheme,
            authenticated_netloc,
            parsed.path,
            parsed.params,
            parsed.query,
            parsed.fragment
        ))
    
    return authenticated_url

@tool
def manage_repository_branch(repo_url: str, local_path: str, branch_name: str = 'main') -> str:
    """
    Clones a GitHub repository branch to a local path or updates it if it already exists.
    Uses GIT_AUTH_TOKEN from environment variables for authentication.

    Args:
        repo_url: The full URL of the GitHub repository (e.g., 'https://github.com/user/repo.git').
        local_path: The local directory path where the repository is or should be cloned.
        branch_name: The specific branch to clone or track (default is 'main').
    
    Returns:
        A status message indicating success or failure.
    """
    try:
        # Normalize the path for Windows
        local_path = os.path.normpath(local_path)
        
        # Get authentication token from environment
        auth_token = os.getenv("GIT_AUTH_TOKEN")
        
        if not auth_token:
            return "Warning: GIT_AUTH_TOKEN not found in environment variables. Attempting without authentication."
        
        # Construct authenticated URL if token is available
        if auth_token:
            authenticated_url = _construct_authenticated_url(repo_url, auth_token)
        else:
            authenticated_url = repo_url
        
        # Check if path exists and if it's a git repository
        is_git_repo = False
        if os.path.exists(local_path):
            try:
                # Check if it's already a git repository
                repo = Repo(local_path)
                is_git_repo = True
            except:
                # Path exists but is not a git repo
                # Check if directory is empty
                if os.path.isdir(local_path) and not os.listdir(local_path):
                    # Directory is empty, we can clone into it
                    is_git_repo = False
                else:
                    return f"Error: Directory {local_path} exists but is not empty and not a git repository."
        
        if not is_git_repo:
            # --- 1. CLONE ---
            # Create parent directories if they don't exist
            parent_dir = os.path.dirname(local_path)
            if parent_dir and not os.path.exists(parent_dir):
                os.makedirs(parent_dir, exist_ok=True)
                
            # Clone a specific branch
            Repo.clone_from(
                url=authenticated_url, 
                to_path=local_path, 
                branch=branch_name
            )
            return f"Successfully cloned branch '{branch_name}' from {repo_url} to {local_path} using authentication."
        
        else:
            # --- 2. UPDATE (PULL) ---
            repo = Repo(local_path)
            
            # Update remote URL to use authenticated URL if token is available
            if auth_token:
                origin = repo.remotes.origin
                origin.set_url(authenticated_url)
            
            # Ensure the current active branch is the one we want to pull
            if repo.active_branch.name != branch_name:
                # Check if the branch exists locally
                if branch_name in [str(branch) for branch in repo.branches]:
                    repo.git.checkout(branch_name)
                else:
                    # Fetch remote branches first
                    repo.remotes.origin.fetch()
                    # Create and checkout new branch tracking remote
                    repo.git.checkout('-b', branch_name, f'origin/{branch_name}')

            # Pull the latest changes from the remote repository
            info = repo.remotes.origin.pull()
            
            # Check if any changes were pulled
            if info and info[0].commit:
                return f"Repository at {local_path} updated with authentication. Pulled new commit: {info[0].commit.hexsha[:8]}."
            else:
                return f"Repository at {local_path} is already up to date on branch '{branch_name}' (authenticated)."
                 
    except GitCommandError as gce:
        # Handle specific Git errors (e.g., branch not found, authorization failure)
        error_msg = str(gce)
        if "authentication failed" in error_msg.lower() or "access denied" in error_msg.lower():
            return f"Authentication failed. Please check your GIT_AUTH_TOKEN. Error: {gce}"
        elif "fatal: could not read" in error_msg.lower():
            return f"Repository not found or access denied. Please check the repository URL and token permissions. Error: {gce}"
        elif "does not exist" in error_msg.lower():
            return f"Branch '{branch_name}' does not exist in the remote repository. Error: {gce}"
        else:
            return f"Git Command Error during operation: {gce}"
    except Exception as e:
        # Handle other errors (e.g., directory permissions)
        return f"An unexpected error occurred: {e}. Please ensure the path is valid and you have write permissions."


def run_integration_test():
    """
    Executes the integration test sequence for manage_repository_branch.
    NOTE: This test requires internet access and a functional Git installation.
    """
    # Create a temporary directory for cloning
    temp_dir = tempfile.mkdtemp()
    local_repo_path = os.path.join(temp_dir, "test_repo")
    
    print(f"Starting Git integration test in temporary directory: {temp_dir}")

    # Use a stable, small, public repository for integration testing
    # We use the GitPython repo itself as it is stable and public.
    TEST_REPO_URL = "https://github.com/mconnect18/mvi-apis.git"
    TEST_BRANCH = "main"

    try:
        # ----------------------------------------------------------------------
        # TEST 1: Initial Clone
        # ----------------------------------------------------------------------
        print("\n--- TEST 1: Initial Clone ---")

        local_repo_path = "C:\\Users\\prash\\Desktop\\Project\\AgenticAI\\support_lang_graph\\codebase"
        result_clone = manage_repository_branch(TEST_REPO_URL, local_repo_path, TEST_BRANCH)
        print(f"Result: {result_clone}")

        assert os.path.exists(local_repo_path), "Clone failed: Local path does not exist."
        assert "Successfully cloned branch" in result_clone, f"Clone failed with unexpected message: {result_clone}"
        
        repo = Repo(local_repo_path)
        assert repo.active_branch.name == TEST_BRANCH, "Clone failed: Wrong branch checked out."

        print("Test 1 Passed (Cloning successful).")

        # ----------------------------------------------------------------------
        # TEST 2: Repository is Already Up-to-Date (Should skip pull)
        # ----------------------------------------------------------------------
        print("\n--- TEST 2: Already Up-to-Date Pull ---")
        # Run immediately after clone, should be up-to-date
        result_uptodate = manage_repository_branch(TEST_REPO_URL, local_repo_path, TEST_BRANCH)
        print(f"Result: {result_uptodate}")

        expected_uptodate_msg = f"Repository at {local_repo_path} is already up to date on branch '{TEST_BRANCH}'."
        assert result_uptodate == expected_uptodate_msg, f"Up-to-date check failed with: {result_uptodate}"
        
        print("Test 2 Passed (Up-to-date check successful).")

        # ----------------------------------------------------------------------
        # TEST 3: Edge Case - Clone to Invalid Path (Negative Test)
        # ----------------------------------------------------------------------
        print("\n--- TEST 3: Invalid URL/Permissions Check (Negative) ---")
        # Use a path where cloning will fail (e.g., trying to clone to a file path)
        invalid_path = os.path.join(temp_dir, "a_file.txt")
        with open(invalid_path, 'w') as f:
            f.write("I am a file, not a directory!")
            
        result_fail = manage_repository_branch("https://invalid.url/test.git", invalid_path, TEST_BRANCH)
        print(f"Result: {result_fail}")
        
        # Expect an error, either GitCommandError (bad URL) or a generic Exception (bad path)
        assert "Error during operation" in result_fail or "An unexpected error occurred" in result_fail, \
               f"Expected failure for invalid path/URL, but got: {result_fail}"

        print("Test 3 Passed (Failure handled gracefully).")

        # NOTE: Testing a "successful pull with new commit" requires a controlled remote, 
        # which is complex. We rely on the internal logic in Test 2 being hit, and 
        # assume the GitPython pull() method works as advertised.
        
        print("\n--- ALL INTEGRATION TESTS COMPLETED SUCCESSFULLY (EXCEPT FULL PULL) ---")

    finally:
        # Clean up the temporary directory
        if os.path.exists(temp_dir):
            #shutil.rmtree(temp_dir)
            print(f"\nCleaned up temporary directory: {temp_dir}")


if __name__ == "__main__":
    run_integration_test()