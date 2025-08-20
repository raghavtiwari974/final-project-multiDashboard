import streamlit as st
import os
import difflib
import shutil
from typing import Dict, Tuple
from pathlib import Path
from collections import Counter
import paramiko
import matplotlib.pyplot as plt
import shlex
import numpy as np

# "Tasks" libs
import pywhatkit
from googlesearch import search
import psutil
from twilio.rest import Client
import cv2
from bs4 import BeautifulSoup
import requests

import streamlit.components.v1 as components

# ---------------------------------------------------------------------------
# Secret Management Helper
# ---------------------------------------------------------------------------
def get_secret(key: str, default: str | None = None) -> str | None:
    """
    Safely retrieve a secret from Streamlit's secrets management.
    Falls back to a default value if the secret is not found or if the
    secrets file (`secrets.toml`) doesn't exist.
    """
    try:
        # st.secrets raises an error if the secrets file is not found.
        return st.secrets[key]
    except Exception:
        # Catches StreamlitSecretNotFoundError, KeyError, etc.
        return default

# ---------------------------------------------------------------------------
# Credentials & Global Constants
# ---------------------------------------------------------------------------
TWILIO_SID   = get_secret("TWILIO_SID", "AC2ccec04e77d14d8b43bad3e0e07a6598")
TWILIO_TOKEN = get_secret("TWILIO_TOKEN", "7e1bde6382bc5d07e328f0bb9f83345c")
TWILIO_NUMBER = get_secret("TWILIO_NUMBER", "+14173522775")
FILE_MANAGER_PASSWORD = get_secret("FILE_MANAGER_PASSWORD", "admin123")

COMMANDS: Dict[str, Tuple[str, bool]] = {
    "Docker Version": ("docker --version", False),
    "Docker Info": ("docker info", False),
    "List Images": ("docker images", False),
    "List Containers (all)": ("docker ps -a", False),
    "Run hello-world": ("docker run --rm hello-world", False),
    "Pull Image (name)": ("docker pull {arg}", True),
    "Remove Image (name/id)": ("docker rmi {arg}", True),
    "Create Container (name) from alpine": ("docker create --name {arg} alpine", True),
    "Start Container": ("docker start {arg}", True),
    "Stop Container": ("docker stop {arg}", True),
    "Remove Container": ("docker rm {arg}", True),
    "Container Logs": ("docker logs {arg}", True),
    "Exec Shell (/bin/sh)": ("docker exec -it {arg} /bin/sh", True),
    "Live Stats": ("docker stats --no-stream", False),
    "System Prune (all)": ("docker system prune -f", False),
    "Prune Dangling Images": ("docker image prune -f", False),
    "Prune Volumes": ("docker volume prune -f", False),
    "List Networks": ("docker network ls", False),
    "Create Network": ("docker network create {arg}", True),
    "Remove Network": ("docker network rm {arg}", True),
    "List Volumes": ("docker volume ls", False),
    "Create Volume": ("docker volume create {arg}", True),
    "Remove Volume": ("docker volume rm {arg}", True),
    "Tag Image": ("docker tag {arg}", True),
    "Push Image": ("docker push {arg}", True),
    "Inspect Container": ("docker inspect {arg}", True),
    "Inspect Image": ("docker inspect {arg}", True),
    "Copy out (ctr:path dest)": ("docker cp {arg}", True),
    "Disk Usage": ("docker system df", False),
    "Image History": ("docker history {arg}", True),
    "Login to Registry": ("docker login", False),
    "Logout from Registry": ("docker logout", False),
    "List Contexts": ("docker context ls", False),
    "Switch Context": ("docker context use {arg}", True),
    "Compose Version": ("docker compose version", False),
    "Compose Up (detached)": ("docker compose up -d", False),
    "Compose Down": ("docker compose down", False),
    "Compose Logs": ("docker compose logs --tail 50", False),
    "List Builder Cache": ("docker builder ls", False),
    "Prune Builder Cache": ("docker builder prune -f", False),
    "Builder Build (Dockerfile)": ("docker build -t {arg}", True),
    "Save Image → tar": ("docker save {arg}", True),
    "Load Image from tar": ("docker load -i {arg}", True),
    "Top (processes in ctr)": ("docker top {arg}", True),
    "Checkpoint create": ("docker checkpoint create {arg}", True),
    "Checkpoint list": ("docker checkpoint ls {arg}", True),
    "Checkpoint rm": ("docker checkpoint rm {arg}", True),
    "Image Digests": ("docker image ls --digests", False),
    "Events (10s)": ("timeout 10 docker events", False),
    "Rename Container": ("docker rename {arg}", True),
    "Commit Container → Image": ("docker commit {arg}", True),
    "Update Container Resources": ("docker update {arg}", True),
    "Exit": ("exit", False),
}

SUBCOMMANDS = {
    "attach","build","builder","checkpoint","commit","compose","config","container","context",
    "cp","create","diff","events","exec","export","history","image","images","import","info",
    "inspect","kill","load","login","logout","logs","network","pause","port","ps","pull","push",
    "rename","restart","rm","rmi","run","save","scan","search","secret","service","stack",
    "start","stats","stop","swarm","system","tag","top","trust","unpause","update","version",
    "volume","wait",
}

# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def autocorrect_cmd(cmd: str) -> tuple[str, str]:
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        return cmd, "Could not parse command; running verbatim."
    if not tokens:
        return cmd, "Empty command; nothing to run."
    note = ""
    if tokens[0] != "docker":
        if difflib.SequenceMatcher(None, tokens[0], "docker").ratio() > 0.6:
            note += f"Auto-corrected '{tokens[0]}' → 'docker'.  "
            tokens[0] = "docker"
        elif tokens[0] in SUBCOMMANDS:
            note += "Inserted missing 'docker' prefix.  "
            tokens.insert(0, "docker")
    if len(tokens) >= 2 and tokens[0] == "docker":
        sub = tokens[1]
        if sub not in SUBCOMMANDS:
            close = difflib.get_close_matches(sub, SUBCOMMANDS, n=1)
            if close and difflib.SequenceMatcher(None, sub, close[0]).ratio() > 0.6:
                note += f"Auto-corrected sub-command '{sub}' → '{close[0]}'.  "
                tokens[1] = close[0]
    return " ".join(tokens), note.strip()

# ---------------------------------------------------------------------------
# Page Setup and Session State
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Multi-Task Dashboard", layout="wide")
st.title("🧠 Multi-Task Streamlit Dashboard")

task = st.sidebar.radio("Choose a Task", [
    "Home", "Medical Report Analyzer", "AI Personal Assistant",
    "WhatsApp MSG",
    "Email Sender",
    "Twilio Call",
    "Send SMS",
    "Read RAM Info",
    "Google Search",
    "Face Swap",
    "Random Art",
    "Web Scraper",
    "Linux Executor",
    "Docker Menu (SSH)",
    "Secure File Manager",
    "Analytics Dashboard",
    "Java Script Task",
    "Tuple vs. List",
    "Automation Tool Devops",
    "Boto3 AWS EC2 Manager",
    "Machine Learning",
    "Category Weight Visualizer",
    "Tiny LLM Explorer",
    "Random Predictor"
])

for key, default in (
    ("medical_chat_history", []),
    ("assistant_chat_history", []),
    ("qa_chain", None),
    ("docker_client", None),
    ("linux_client", None),
    ("file_manager_authenticated", False),
    ("art_image", None),
    ("art_prompt", "Your generated art will appear here."),
):
    st.session_state.setdefault(key, default)

# ===========================================================================
#                           MAIN APP LOGIC
# ===========================================================================
if task == "Home":
    st.subheader("🏠 Welcome to Multi-Task Dashboard")
    st.markdown("Choose a task from the left sidebar to begin!")

elif task == "Medical Report Analyzer":
    import fitz
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    from langchain.vectorstores import Chroma
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain.chains import RetrievalQA

    google_api_key = get_secret("GOOGLE_API_KEY", "AIzaSyC5hFpd3IWzM3MT32RqFjUx1RReeHrHIM4")
    os.environ["GOOGLE_API_KEY"] = google_api_key
    st.subheader("🩺 AI-Powered Medical Report Analyzer")

    def read_file(file_path):
        try:
            if file_path.endswith(".pdf"):
                text = ""
                with fitz.open(file_path) as doc:
                    for page in doc:
                        text += page.get_text()
                return text.strip()
            elif file_path.endswith(".txt"):
                with open(file_path, "r", encoding="utf-8") as f:
                    return f.read().strip()
            else:
                return "❌ Unsupported file type."
        except Exception as e:
            return f"❌ Error reading file: {str(e)}"

    def process_file(uploaded_file):
        ext = uploaded_file.name.split('.')[-1].lower()
        if ext not in ['pdf', 'txt']:
            return "❌ Only PDF or TXT files are supported."

        file_path = f"temp_uploaded.{ext}"
        with open(file_path, "wb") as f:
            f.write(uploaded_file.read())

        text = read_file(file_path)
        if not text or text.startswith("❌"):
            return text

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        docs = splitter.create_documents([text])
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        vectorstore = Chroma.from_documents(docs, embedding=embeddings)

        llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=0.7,
            convert_system_message_to_human=True
        )

        st.session_state.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=vectorstore.as_retriever(),
            return_source_documents=False
        )
        return "✅ File processed! Ask questions below."

    def show_chat():
        for user_msg, bot_msg in st.session_state.medical_chat_history:
            with st.chat_message("user"):
                st.markdown(user_msg)
            with st.chat_message("assistant"):
                st.markdown(bot_msg)

    uploaded_file = st.file_uploader("📄 Upload your medical report (PDF or TXT)", type=["pdf", "txt"])
    if uploaded_file:
        status = process_file(uploaded_file)
        if "✅" in status:
            st.success(status)
        else:
            st.error(status)

    if st.session_state.qa_chain:
        show_chat()
        user_input = st.chat_input("Ask a question about your medical report...")
        if user_input:
            with st.chat_message("user"):
                st.markdown(user_input)

            response = st.session_state.qa_chain.run(user_input)

            with st.chat_message("assistant"):
                st.markdown(response)

            st.session_state.medical_chat_history.append((user_input, response))
    else:
        st.info("Please upload a medical report to get started.")

elif task == "AI Personal Assistant":

    @st.cache_data
    def fetch_website_content():
        response = requests.get("https://raghavtiwari.netlify.app/")
        return response.text

    aiwarriorscontent = fetch_website_content()

    from openai import OpenAI
    gemini_api_key = get_secret("GEMINI_API_KEY", "AIzaSyBu1lILT0UvPoYzRrlb1edfFol8JzgRL3g")
    gemini_model = OpenAI(
        api_key=gemini_api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    st.subheader("My Portfolio Details")
    st.markdown("Ask me anything related to the website content below:")

    def lwaibot(user_prompt):
        mymsg = [
            {"role": "system", "content": f"Get My Details deeply from this HTML page content:\n{aiwarriorscontent}"},
            {"role": "user", "content": user_prompt}
        ]
        response = gemini_model.chat.completions.create(
            model="gemini-1.5-flash",
            messages=mymsg
        )
        return response.choices[0].message.content

    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_input("💬 Enter your query:", placeholder="E.g. Ask About My Portfolio Details?")
        submitted = st.form_submit_button("Send")

    if submitted and user_input:
        with st.spinner("Thinking..."):
            reply = lwaibot(user_input)
            st.session_state.assistant_chat_history.append(("You", user_input))
            st.session_state.assistant_chat_history.append(("Bot", reply))

    st.subheader("📝 Chat History")
    for role, message in reversed(st.session_state.assistant_chat_history):
        if role == "You":
            st.markdown(f"**🧑‍💻 {role}:** {message}")
        else:
            st.markdown(f"**🤖 {role}:** {message}")

elif task == "WhatsApp MSG":
    st.title("🛠 WhatsApp Automation")
    st.header("📲 Send WhatsApp Message")
    phone = st.text_input("Recipient Phone Number", "+91")
    message = st.text_input("Message", "Hello")
    hour = st.number_input("Hour (24H)", 0, 23, 12)
    minute = st.number_input("Minute", 0, 59, 0)
    if st.button("Send Message"):
        pywhatkit.sendwhatmsg(phone, message, int(hour), int(minute))
        st.success("Message scheduled!")

elif task == "Email Sender":
    st.title("🛠 Email Sender")
    st.header("📧 Send Email")
    sender = st.text_input("G-Mail Address")
    app_pass = st.text_input("App Password", type="password")
    subj = st.text_input("Subject")
    body = st.text_area("Email Body")
    recipient = st.text_input("Recipient Email")
    if st.button("Send Email"):
        pywhatkit.send_mail(sender, app_pass, subj, body, recipient)
        st.success("Email sent!")

elif task == "Twilio Call":
    st.title("🛠 Twilio Call")
    st.header("📞 Place a Call (Twilio)")
    to_num = st.text_input("Recipient Number")
    if st.button("Call Now"):
        try:
            client = Client(TWILIO_SID, TWILIO_TOKEN)
            call = client.calls.create(
                url="http://demo.twilio.com/docs/classic.mp3",
                from_=TWILIO_NUMBER,
                to=to_num,
            )
            st.success(f"Call placed! SID {call.sid}")
        except Exception as e:
            st.error(f"Error: {e}")

elif task == "Send SMS":
    st.title("🛠 Send SMS")
    st.header("✉ Send SMS (Twilio)")
    to_num = st.text_input("Recipient Number")
    msg = st.text_input("Message Body")
    if st.button("Send SMS"):
        try:
            client = Client(TWILIO_SID, TWILIO_TOKEN)
            res = client.messages.create(body=msg, from_=TWILIO_NUMBER, to=to_num)
            st.success(f"SMS queued. SID {res.sid}")
        except Exception as e:
            st.error(f"Error: {e}")

elif task == "Read RAM Info":
    st.title("🛠 System RAM Info")
    st.header("💻 System Memory")
    mem = psutil.virtual_memory()
    st.write(f"*Total:* {mem.total/1e9:.2f} GB")
    st.write(f"*Available:* {mem.available/1e9:.2f} GB")
    st.write(f"*Used:* {mem.used/1e9:.2f} GB ({mem.percent} %)")

elif task == "Google Search":
    st.title("🛠 Google Search")
    st.header("🔎 Google Top-5")
    q = st.text_input("Search query")
    if st.button("Search"):
        try:
            hits = list(search(q, num_results=5))
            st.text_area("Results", "\n".join(f"{i+1}. {u}" for i, u in enumerate(hits)), height=160)
        except Exception as e:
            st.error(f"Error: {e}")

elif task == "Face Swap":
    st.title("🛠 Face Swap via OpenCV")
    st.header("😎 Face Swap (from uploaded images)")
    st.markdown("Upload two images, and I'll swap the faces!")

    col1, col2 = st.columns(2)
    with col1:
        img1_file = st.file_uploader("Upload Image 1 (the 'base' image)", type=['jpg', 'jpeg', 'png'])
    with col2:
        img2_file = st.file_uploader("Upload Image 2 (the 'source' face)", type=['jpg', 'jpeg', 'png'])

    if img1_file and img2_file:
        # Read images into OpenCV format
        img1_bytes = np.asarray(bytearray(img1_file.read()), dtype=np.uint8)
        img1 = cv2.imdecode(img1_bytes, 1)

        img2_bytes = np.asarray(bytearray(img2_file.read()), dtype=np.uint8)
        img2 = cv2.imdecode(img2_bytes, 1)

        # Display uploaded images
        st.image([img1, img2], caption=["Image 1 (Base)", "Image 2 (Source Face)"], channels="BGR", width=300)

        if st.button("🎭 Swap Faces"):
            with st.spinner("Finding faces and swapping..."):
                face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

                def get_face(image):
                    """Detects the first face and returns its bounding box and cropped image."""
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray, 1.1, 5)
                    if len(faces) > 0:
                        (x, y, w, h) = faces[0]
                        return faces[0], image[y:y+h, x:x+w]
                    return None, None

                box1, face1 = get_face(img1)
                _, face2 = get_face(img2)

                if face1 is not None and face2 is not None:
                    x, y, w, h = box1
                    face2_resized = cv2.resize(face2, (w, h))
                    swapped_image = img1.copy()
                    swapped_image[y:y+h, x:x+w] = face2_resized
                    st.subheader("🎉 Swapped Result")
                    st.image(swapped_image, caption="Face-swapped image", channels="BGR")
                    st.success("Swap complete!")
                else:
                    st.error("Could not detect a face in one or both images. Please try different photos.")
    else:
        st.info("Please upload two images to proceed.")

elif task == "Random Art":
    st.title("🎨 AI-Powered Generative Art")
    st.header("Create Artwork from a Prompt")
    st.markdown("Describe the art you want to see. For example: _'Many vibrant circles on a dark canvas'_ or _'A few pastel lines'_.")

    # Initialize session state
    if 'art_image' not in st.session_state:
        st.session_state.art_image = np.full((500, 500, 3), (0,0,0), dtype=np.uint8)

    # --- UI Controls ---
    prompt = st.text_input("Enter your art prompt:", "A hundred vibrant circles on a dark canvas")
    
    # Advanced controls in an expander
    with st.expander("Advanced Controls (used if prompt is unclear)"):
        col1, col2 = st.columns(2)
        with col1:
            shape_type_adv = st.selectbox("Shape Type", ["Circles", "Rectangles", "Lines"], key="adv_shape")
            num_shapes_adv = st.slider("Number of Shapes", 10, 1000, 100, key="adv_num")
        with col2:
            # Added "Reds" and ability to parse it from prompt
            color_theme_adv = st.selectbox("Color Theme", ["Vibrant", "Pastel", "Grayscale", "Blues", "Reds"], key="adv_color")
            bg_color_hex = st.color_picker("Background Color", "#000000")

    if st.button("✨ Generate Art from Prompt"):
        with st.spinner("Interpreting prompt and creating art..."):
            # Simple prompt parsing
            prompt_lower = prompt.lower()
            
            # Determine shape
            if "circle" in prompt_lower: shape_type = "Circles"
            elif "rectangle" in prompt_lower or "box" in prompt_lower: shape_type = "Rectangles"
            elif "line" in prompt_lower: shape_type = "Lines"
            else: shape_type = shape_type_adv

            # Determine number of shapes
            if "few" in prompt_lower: num_shapes = np.random.randint(10, 50)
            elif "many" in prompt_lower or "lot" in prompt_lower: num_shapes = np.random.randint(200, 500)
            else: num_shapes = num_shapes_adv

            # Determine color theme
            if "vibrant" in prompt_lower: color_theme = "Vibrant"
            elif "pastel" in prompt_lower: color_theme = "Pastel"
            elif "gray" in prompt_lower or "grey" in prompt_lower: color_theme = "Grayscale"
            elif "blue" in prompt_lower: color_theme = "Blues"
            elif "red" in prompt_lower: color_theme = "Reds"
            else: color_theme = color_theme_adv

            # --- Color Generation Logic ---
            def get_random_color(theme):
                if theme == "Vibrant": return tuple(int(x) for x in np.random.randint(0, 256, 3))
                elif theme == "Pastel": return tuple(int(x) for x in np.random.randint(150, 256, 3))
                elif theme == "Grayscale":
                    val = int(np.random.randint(0, 256))
                    return (val, val, val)
                elif theme == "Blues":
                    return (int(np.random.randint(0, 50)), int(np.random.randint(50, 150)), int(np.random.randint(150, 256)))
                elif theme == "Reds":
                    return (int(np.random.randint(150, 256)), int(np.random.randint(0, 50)), int(np.random.randint(0, 50)))
                return (255, 255, 255)

            # --- Image Generation ---
            hex_bg = bg_color_hex.lstrip('#')
            bgr_bg = tuple(int(hex_bg[i:i+2], 16) for i in (4, 2, 0))
            
            img = np.full((500, 500, 3), bgr_bg, dtype=np.uint8)

            for _ in range(num_shapes):
                col = get_random_color(color_theme)
                if shape_type == "Circles":
                    cv2.circle(img, tuple(np.random.randint(0, 500, 2)), int(np.random.randint(5, 80)), col, -1)
                elif shape_type == "Rectangles":
                    pt1 = tuple(np.random.randint(0, 500, 2))
                    pt2 = (pt1[0] + np.random.randint(10, 100), pt1[1] + np.random.randint(10, 100))
                    cv2.rectangle(img, pt1, pt2, col, -1)
                elif shape_type == "Lines":
                    cv2.line(img, tuple(np.random.randint(0, 500, 2)), tuple(np.random.randint(0, 500, 2)), col, np.random.randint(1, 10))
            
            st.session_state.art_image = img
            st.session_state.art_prompt = prompt

    # --- Display the generated art ---
    st.subheader("Your Masterpiece")
    st.image(st.session_state.art_image, channels="BGR", caption=st.session_state.art_prompt)

elif task == "Web Scraper":
    st.title("🛠 Web Scraper")
    st.header("🌐 Simple Web Scraper")
    url = st.text_input("URL", "https://example.com")
    if st.button("Scrape"):
        try:
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.content, "html.parser")
            st.subheader("Title")
            st.write(soup.title.string if soup.title else "No title")
            st.subheader("Text")
            st.text_area("Body", soup.get_text("\n"), height=300)
        except Exception as e:
            st.error(f"Error: {e}")

# ===========================================================================
#                           LINUX EXECUTOR
# ===========================================================================
elif task == "Linux Executor":
    st.title("🐧 Linux Command Executor")
    st.sidebar.subheader("Linux SSH Connection")
    l_host = st.sidebar.text_input("Host", key="l_host")
    l_user = st.sidebar.text_input("Username", value="root", key="l_user")
    l_pass = st.sidebar.text_input("Password", type="password", key="l_pass")
    if st.sidebar.button("Connect / Reconnect"):
        if not (l_host and l_user and l_pass):
            st.sidebar.error("Host / user / password required")
        else:
            try:
                client = paramiko.SSHClient()
                client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
                client.connect(l_host, 22, l_user, l_pass, timeout=30, banner_timeout=30)
                st.session_state.linux_client = client
                st.sidebar.success("Connected ✔")
            except Exception as e:
                st.session_state.linux_client = None
                st.sidebar.error(f"Connect failed: {e}")
    if st.sidebar.button("Disconnect"):
        if st.session_state.linux_client:
            try:
                st.session_state.linux_client.close()
            except:
                pass
        st.session_state.linux_client = None
        st.sidebar.info("Disconnected")
    client: paramiko.SSHClient | None = st.session_state.linux_client
    tab1, tab2 = st.tabs(["Red Hat Cheatsheet", "Command Executor"])
    with tab1:
        st.header("📘 Red Hat Command Cheatsheet")
        st.write("Common Red Hat Linux commands for reference:")
        categories = {
            "File Operations": [
                "ls", "pwd", "cd", "mkdir", "rmdir", "rm -r", "cp", "mv", "touch", "cat",
                "more", "less", "head", "tail", "find", "locate", "stat"
            ],
            "Permissions": [
                "chmod", "chown", "chgrp", "umask"
            ],
            "Package Management": [
                "yum install", "yum remove", "yum update", "rpm -ivh", "dnf install"
            ],
            "Process Management": [
                "ps aux", "top", "htop", "kill", "killall", "free -h"
            ],
            "Disk Management": [
                "df -h", "du -sh"
            ],
            "Networking": [
                "ip addr", "ping", "curl", "wget", "netstat -tuln", "ss -tuln", "scp", "ssh"
            ],
            "User Management": [
                "adduser", "passwd", "userdel", "groupadd", "usermod -aG"
            ],
            "System Management": [
                "reboot", "shutdown -h now", "systemctl status", "systemctl restart", "journalctl -xe"
            ]
        }
        for category, commands in categories.items():
            with st.expander(category):
                for cmd in commands:
                    st.code(cmd)
    with tab2:
        st.header("🔐 Run Linux Command over SSH")
        if client is None:
            st.warning("Please connect to a Linux host first using the sidebar")
        else:
            cmd = st.text_input("Command to execute", "ls -l")
            if st.button("Execute"):
                try:
                    stdin, stdout, stderr = client.exec_command(cmd)
                    out = stdout.read().decode()
                    err = stderr.read().decode()
                    exit_code = stdout.channel.recv_exit_status()
                    st.text_area("Output", out or "(no output)", height=300)
                    if err:
                        st.error(f"Error:\n{err}")
                    if exit_code != 0:
                        st.error(f"Command exited with code {exit_code}")
                    else:
                        st.success("Command executed successfully")
                except Exception as e:
                    st.error(f"SSH error: {e}")

# ===========================================================================
#                           DOCKER MENU (SSH)
# ===========================================================================
elif task == "Docker Menu (SSH)":
    st.title("🐳 Docker Menu over SSH")
    st.sidebar.subheader("Docker SSH Connection")
    d_host = st.sidebar.text_input("Host", key="d_host")
    d_user = st.sidebar.text_input("Username", value="root", key="d_user")
    d_pass = st.sidebar.text_input("Password", type="password", key="d_pass")
    if st.sidebar.button("Connect / Reconnect"):
        if not (d_host and d_user and d_pass):
            st.sidebar.error("Host / user / password required")
        else:
            try:
                client = paramiko.SSHClient()
                client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
                client.connect(d_host, 22, d_user, d_pass, timeout=30, banner_timeout=30)
                st.session_state.docker_client = client
                st.sidebar.success("Connected ✔")
            except Exception as e:
                st.session_state.docker_client = None
                st.sidebar.error(f"Connect failed: {e}")
    if st.sidebar.button("Disconnect"):
        if st.session_state.docker_client:
            try:
                st.session_state.docker_client.close()
            except:
                pass
        st.session_state.docker_client = None
        st.sidebar.info("Disconnected")
    client: paramiko.SSHClient | None = st.session_state.docker_client
    choice = st.selectbox(
        "Pick a Docker command:",
        ["📝 Custom command"] + sorted(COMMANDS.keys()),
    )
    cmd_to_run, fix_note = "", ""
    if choice == "📝 Custom command":
        raw = st.text_area("Enter full command", "docker ps -a", height=70)
        if raw.strip():
            cmd_to_run, fix_note = autocorrect_cmd(raw.strip())
    else:
        tmpl, needs_arg = COMMANDS[choice]
        if needs_arg:
            arg = st.text_input("Required argument(s)")
            cmd_to_run = tmpl.format(arg=arg) if arg else ""
        else:
            cmd_to_run = tmpl
    if st.button("▶ Run"):
        if client is None:
            st.error("Connect first")
        elif not cmd_to_run:
            st.warning("No command specified")
        else:
            if fix_note:
                st.info(fix_note)
            st.markdown(f"*Running:* {cmd_to_run}")
            try:
                stdin, stdout, stderr = client.exec_command(cmd_to_run)
                output = stdout.read().decode() + stderr.read().decode()
                exit_code = stdout.channel.recv_exit_status()
                st.code(output or "(no output)")
                if exit_code == 0:
                    st.success("Done ✓")
                else:
                    st.error(f"Exit code {exit_code}")
            except Exception as e:
                st.error(f"SSH error: {e}")
    st.caption(
        "© 2025 Docker SSH Menu – auto-corrects minor typos and runs both one-click "
        "and free-form Docker commands on a remote host (password auth, port 22)."
    )

# ===========================================================================
#                           SECURE FILE MANAGER
# ===========================================================================
elif task == "Secure File Manager":
    st.title("🔒 Secure File Management Dashboard")
    if not st.session_state.file_manager_authenticated:
        entered_pw = st.text_input("Enter File Manager password", type="password")
        if st.button("Login to File Manager"):
            if entered_pw == FILE_MANAGER_PASSWORD:
                st.session_state.file_manager_authenticated = True
                st.success("Access granted.")
                st.rerun()
            else:
                st.error("Incorrect password. Try again.")
        st.stop()
    directory = st.text_input("📂 Enter the directory path:", placeholder="e.g., C:/Users/YourUser/Desktop")
    if directory and os.path.isdir(directory):
        st.markdown("### 📜 Files & Folders")
        search_query = st.text_input("🔍 Search")
        files = os.listdir(directory)
        files = sorted(files)
        filtered_files = [f for f in files if search_query.lower() in f.lower()]
        file_types = []
        if not filtered_files:
            st.info("No matching files.")
        else:
            for f in filtered_files:
                full_path = os.path.join(directory, f)
                file_type = "📁 Folder" if os.path.isdir(full_path) else f"📄 File ({Path(f).suffix})"
                size = os.path.getsize(full_path) / 1024
                st.write(f"{f}** — {file_type} — {size:.2f} KB")
                if os.path.isfile(full_path):
                    with open(full_path, "rb") as file:
                        st.download_button("⬇ Download", data=file, file_name=f)
                    file_types.append(Path(f).suffix)
        st.markdown("### 📊 File Type Distribution")
        if file_types:
            type_counts = Counter(file_types)
            fig, ax = plt.subplots()
            ax.pie(type_counts.values(), labels=type_counts.keys(), autopct='%1.1f%%')
            ax.axis('equal')
            st.pyplot(fig)
        else:
            st.info("No files to visualize.")
        st.markdown("---")
        st.subheader("📤 Upload File")
        uploaded_file = st.file_uploader("Choose a file to upload")
        if uploaded_file:
            save_path = os.path.join(directory, uploaded_file.name)
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.success(f"Uploaded '{uploaded_file.name}' successfully.")
        st.markdown("---")
        st.subheader("✏ Rename File/Folder")
        old_name = st.text_input("Old name")
        new_name = st.text_input("New name")
        if st.button("Rename"):
            try:
                os.rename(os.path.join(directory, old_name), os.path.join(directory, new_name))
                st.success("Renamed successfully.")
            except Exception as e:
                st.error(f"Error: {e}")
        st.markdown("---")
        st.subheader("🗑 Delete File or Directory")
        delete_name = st.text_input("Name to delete")
        if st.button("Delete"):
            try:
                path = os.path.join(directory, delete_name)
                if os.path.isfile(path):
                    os.remove(path)
                    st.success("File deleted.")
                elif os.path.isdir(path):
                    shutil.rmtree(path)
                    st.success("Directory deleted.")
                else:
                    st.warning("Not found.")
            except Exception as e:
                st.error(f"Error: {e}")
        st.markdown("---")
        st.subheader("📦 Create New Folder")
        folder_name = st.text_input("New folder name")
        if st.button("Create Directory"):
            try:
                os.makedirs(os.path.join(directory, folder_name), exist_ok=True)
                st.success("Folder created.")
            except Exception as e:
                st.error(f"Error: {e}")
    else:
        if directory:
            st.error("Invalid path. Please ensure it's an existing directory.")

# ===========================================================================
#                           ANALYTICS DASHBOARD
# ===========================================================================
elif task == "Analytics Dashboard":
    st.title("📈 Analytics Dashboard")
    st.header("Sample Data Visualization")
    st.write("This is a sample analytics dashboard showing a bar chart of random data.")
    categories = ["A", "B", "C", "D", "E"]
    values = np.random.randint(10, 100, size=5)
    fig, ax = plt.subplots()
    ax.bar(categories, values, color='skyblue')
    ax.set_xlabel("Categories")
    ax.set_ylabel("Values")
    ax.set_title("Sample Bar Chart")
    st.pyplot(fig)
    st.write("Select different dashboards from the sidebar to explore other functionalities.")
    
elif task == "Java Script Task":
    st.title("🧰 HTML Micro-Apps")
    st.write("Select a tool. Each is an HTML micro-app rendered inside Streamlit.")

    PAGES = {
        "📸 Camera Capture": "camera.html",
        "🎥 Webcam Recorder": "video.html",
        "🛍️ Product Catalog": "count.html",
        "🌍 Smart Map": "geol.html",
        "🌐 Show My IP": "ip.html",
        "📤 Social Share": "post.html",
        "📲 WhatsApp Sender": "wht.html",
        "📤 Mail": "mail.html",
    }

    # Use a selectbox in the main area to avoid sidebar conflicts
    choice = st.selectbox("Choose a tool:", list(PAGES.keys()))
    html_path = Path(__file__).parent / "html" / PAGES[choice]

    # Render the chosen HTML file
    try:
        html_code = html_path.read_text(encoding="utf-8")
        components.html(html_code, height=900, scrolling=True)
    except FileNotFoundError:
        st.error(f"Could not find **{html_path.name}**. "
                 "Make sure it's inside the 'html' subfolder next to this script.")
elif task == "Tuple vs. List":
    st.title("🐍 Python: Tuple vs. List")
    st.header("Key Technical Differences")
    st.markdown("""
Understanding the **technical differences** between Tuples and Lists in Python is essential for writing efficient and safe code. Below is a comparison:
""")

    st.subheader("📊 Technical Comparison")

    comparison_data = {
        "Feature": [
            "Mutability",
            "Syntax",
            "Performance",
            "Memory Usage",
            "Use Case",
            "Methods Available",
            "Can be Dictionary Key"
        ],
        "List": [
            "Mutable",
            "[1, 2, 3]",
            "Slower than tuple",
            "Higher",
            "Homogeneous/Heterogeneous data, dynamic data",
            "Many (append, remove, sort, etc.)",
            "No"
        ],
        "Tuple": [
            "Immutable",
            "(1, 2, 3)",
            "Faster than list",
            "Lower",
            "Fixed data, integrity & hashable keys",
            "Very few (count, index)",
            "Yes"
        ]
    }

    st.dataframe(comparison_data, use_container_width=True)

    st.subheader("🧪 Code Examples")

    with st.expander("📌 List Example"):
        st.code("""
my_list = [1, 2, 3]
my_list.append(4)
my_list[0] = 99
print(my_list)  # Output: [99, 2, 3, 4]
""", language="python")

    with st.expander("📌 Tuple Example"):
        st.code("""
my_tuple = (1, 2, 3)
# my_tuple.append(4)  # ❌ AttributeError
# my_tuple[0] = 99    # ❌ TypeError
print(my_tuple)  # Output: (1, 2, 3)
""", language="python")

    st.subheader("🧠 Summary")

    st.markdown("""
- ✅ Use **tuples** when your data should not change — they are faster and safer.
- ✅ Use **lists** when you need to modify, sort, or dynamically add/remove elements.
""")
    st.subheader("5. Hashability (Dictionary Keys & Set Elements)")
    st.markdown("""
    - Because they are immutable, tuples are **hashable** (as long as their elements are also hashable). This means they can be used as keys in a dictionary or as elements in a set.
    - Lists are not hashable and cannot be used for these purposes.
    """)
    st.code("""
# Tuples can be dictionary keys
my_dict = {(1, 2): "a coordinate"}
print(my_dict[(1, 2)]) # Works fine

# Lists cannot be dictionary keys
# my_dict_error = {[1, 2]: "a coordinate"} # This would raise a TypeError: unhashable type: 'list'
""", language="python")

elif task == "Automation Tool Devops":
    import os
    import git
    import subprocess

    st.title("🚀 DevOps Automation Tool")

    # User Inputs
    repo_url = st.text_input("🔗 Enter GitHub Repository URL (HTTP/SSH):")
    docker_hub_username = st.text_input("🐳 Enter your DockerHub username:")

    # Status Placeholder
    status = st.empty()

    # Clone Repo
    def clone_repo(repo_url):
        if os.path.exists("cloned_repo"):
            status.warning("Removing old repository...")
            shutil.rmtree("cloned_repo")

        status.info("Cloning repository...")
        git.Repo.clone_from(repo_url, "cloned_repo")
        status.success("✅ Repository cloned successfully!")

    # Build Docker Image
    def build_docker_image():
        status.info("Building Docker image...")
        result = subprocess.run(["docker", "build", "-t", "devops-automation-tool", "cloned_repo"], capture_output=True, text=True)
        if result.returncode == 0:
            status.success("✅ Docker image built successfully!")
        else:
            status.error(f"❌ Docker build failed!\n{result.stderr}")

    # Push Docker Image
    def push_to_docker_hub(username):
        status.info("Tagging and pushing image to Docker Hub...")
        tag_result = subprocess.run(["docker", "tag", "devops-automation-tool", f"{username}/devops-automation-tool:latest"], capture_output=True, text=True)
        if tag_result.returncode != 0:
            status.error(f"❌ Docker tag failed!\n{tag_result.stderr}")
            return

        push_result = subprocess.run(["docker", "push", f"{username}/devops-automation-tool:latest"], capture_output=True, text=True)
        if push_result.returncode == 0:
            status.success("✅ Image pushed to Docker Hub!")
        else:
            status.error(f"❌ Docker push failed!\n{push_result.stderr}")

    # Deploy to Kubernetes
    def deploy_kubernetes():
        status.info("Applying Kubernetes deployment...")
        result = subprocess.run(["kubectl", "apply", "-f", "k8s-deployment.yaml"], capture_output=True, text=True)
        if result.returncode == 0:
            status.success("✅ Application deployed on Kubernetes!")
        else:
            status.error(f"❌ Kubernetes deployment failed!\n{result.stderr}")

    # Execute Steps
    if st.button("⚙️ Start Automation"):
        if repo_url and docker_hub_username:
            try:
                clone_repo(repo_url)
                build_docker_image()
                push_to_docker_hub(docker_hub_username)
                deploy_kubernetes()
                st.balloons()
                st.success("🎉 All tasks completed successfully!")
            except Exception as e:
                st.error(f"🚫 Error occurred: {e}")
        else:
            st.warning("⚠️ Please fill in all input fields.")

elif task == "Boto3 AWS EC2 Manager":
    import boto3

    st.title("Boto3 AWS EC2 Manager")

    # User inputs
    st.sidebar.header("🔐 AWS Credentials")
    access_key = st.sidebar.text_input("AWS Access Key", type="password")
    secret_key = st.sidebar.text_input("AWS Secret Key", type="password")
    region = st.sidebar.text_input("Region", value="us-east-1")

    st.header("🖥️ EC2 Instance Configuration")
    ami_id = st.text_input("AMI ID", value="ami-0c55b159cbfafe1f0")  # Default Amazon Linux 2
    instance_type = st.selectbox("Instance Type", ["t2.micro", "t2.small", "t2.medium"])
    key_name = st.text_input("Key Pair Name")
    instance_id = st.text_input("Instance ID to Terminate (for Terminate option)")

    # Launch EC2
    if st.button("🚀 Launch EC2 Instance"):
        try:
            ec2 = boto3.resource(
                'ec2',
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                region_name=region
            )

            instances = ec2.create_instances(
                ImageId=ami_id,
                InstanceType=instance_type,
                KeyName=key_name,
                MinCount=1,
                MaxCount=1
            )
            instance = instances[0]
            st.info("Launching EC2 instance...")
            instance.wait_until_running()
            instance.reload()
            st.success(f"Launched! ✅\n\n**Instance ID:** {instance.id}\n\n**Public IP:** {instance.public_ip_address}")

        except Exception as e:
            st.error(f"❌ Error: {e}")

    # Terminate EC2
    if st.button("🛑 Terminate EC2 Instance"):
        try:
            ec2 = boto3.resource(
                'ec2',
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                region_name=region
            )
            instance = ec2.Instance(instance_id)
            st.info(f"Terminating instance {instance_id}...")
            instance.terminate()
            instance.wait_until_terminated()
            st.success("Instance terminated ✅")
        except Exception as e:
            st.error(f"❌ Error: {e}")

elif task == "Machine Learning":
    import pandas as pd
    from sklearn.impute import KNNImputer
    from sklearn.experimental import enable_iterative_imputer
    from sklearn.impute import IterativeImputer

    st.title("🔍 Data Imputation Techniques Explorer")
    st.write("Upload a dataset and apply different missing value imputation techniques interactively.")

    uploaded_file = st.file_uploader("📂 Upload a CSV file", type=["csv"])

    imputation_methods = [
        "Mean", "Median", "Mode", "Forward Fill", "Backward Fill",
        "Constant Value", "KNN (K Nearest Neighbors)", "Iterative Imputer (MICE)"
    ]
    method = st.sidebar.selectbox("🛠 Select Imputation Method", imputation_methods)

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.subheader("🧾 Original Dataset")
        st.dataframe(df)

        df_imputed = df.copy()
        st.markdown("## 🧪 Imputation Process")

        if method == "Mean":
            for col in df.select_dtypes(include=[np.number]):
                df_imputed[col].fillna(df[col].mean(), inplace=True)
        elif method == "Median":
            for col in df.select_dtypes(include=[np.number]):
                df_imputed[col].fillna(df[col].median(), inplace=True)
        elif method == "Mode":
            for col in df.columns:
                df_imputed[col].fillna(df[col].mode()[0], inplace=True)
        elif method == "Forward Fill":
            df_imputed.fillna(method="ffill", inplace=True)
        elif method == "Backward Fill":
            df_imputed.fillna(method="bfill", inplace=True)
        elif method == "Constant Value":
            const_value = st.sidebar.text_input("Enter constant value to fill", value="Unknown")
            df_imputed.fillna(const_value, inplace=True)
        elif method == "KNN (K Nearest Neighbors)":
            k = st.sidebar.slider("Number of Neighbors (K)", 1, 10, 3)
            imputer = KNNImputer(n_neighbors=k)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if not numeric_cols.empty:
                df_imputed[numeric_cols] = imputer.fit_transform(df[numeric_cols])
            else:
                st.warning("KNN Imputation requires numeric columns.")
        elif method == "Iterative Imputer (MICE)":
            imputer = IterativeImputer()
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if not numeric_cols.empty:
                df_imputed[numeric_cols] = imputer.fit_transform(df[numeric_cols])
            else:
                st.warning("Iterative Imputation requires numeric columns.")

        st.subheader("📊 Imputed Dataset")
        st.dataframe(df_imputed)

        st.download_button(
            label="💾 Download Imputed CSV",
            data=df_imputed.to_csv(index=False).encode(),
            file_name="imputed_data.csv",
            mime="text/csv"
        )
    else:
        st.info("👆 Upload a CSV file to begin.")

elif task == "Category Weight Visualizer":
    import pandas as pd

    st.title("📊 Category Weight Visualizer on Dropping a Category")
    st.markdown("This app helps you understand how dropping a category affects the distribution of a categorical variable.")

    uploaded_file = st.file_uploader("📂 Upload a CSV file", type=["csv"], key="cat_weight_uploader")

    if uploaded_file:
        df = pd.read_csv(uploaded_file)

        st.subheader("🔍 Preview of Uploaded Dataset")
        st.dataframe(df.head())

        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        if not cat_cols:
            st.warning("⚠️ No categorical columns found in the uploaded dataset.")
        else:
            selected_col = st.selectbox("🧩 Select a Categorical Column", cat_cols)

            if selected_col:
                unique_values = df[selected_col].dropna().unique().tolist()
                drop_value = st.selectbox("🗑️ Select Category to Drop", unique_values)

                original_counts = df[selected_col].value_counts(normalize=True) * 100

                df_filtered = df[df[selected_col] != drop_value]
                new_counts = df_filtered[selected_col].value_counts(normalize=True) * 100

                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("📊 Original Category Distribution")
                    st.bar_chart(original_counts)
                    fig1, ax1 = plt.subplots()
                    ax1.pie(original_counts, labels=original_counts.index, autopct='%1.1f%%')
                    st.pyplot(fig1)

                with col2:
                    st.subheader(f"📉 Distribution After Dropping '{drop_value}'")
                    st.bar_chart(new_counts)
                    fig2, ax2 = plt.subplots()
                    ax2.pie(new_counts, labels=new_counts.index, autopct='%1.1f%%')
                    st.pyplot(fig2)

                st.markdown("### 📥 Download Filtered Dataset (without dropped category)")
                st.download_button(
                    "Download CSV",
                    data=df_filtered.to_csv(index=False).encode('utf-8'),
                    file_name='filtered_data.csv',
                    mime='text/csv'
                )
    else:
        st.info("👆 Please upload a CSV file to get started.")

    st.markdown("---")
    st.caption("✅ Built with Python & Streamlit — Understand impact of category drops easily.")

elif task == "Tiny LLM Explorer":
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
    import torch

    @st.cache_resource
    def load_toy_model():
        model = GPT2LMHeadModel.from_pretrained("gpt2")
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        return model, tokenizer

    model, tokenizer = load_toy_model()

    config = model.config
    st.title("🧬 Toy LLM Explorer (GPT‑2 Model as Proxy)")

    st.subheader("📐 Model Architecture Summary")
    st.write(f"- **Hidden layers**: {config.n_layer}\n"
             f"- **Hidden size**: {config.hidden_size}\n"
             f"- **FFN size**: {config.n_inner or config.hidden_size*4}\n"
             f"- **Activation**: {config.activation_function}\n"
             f"- **Attention heads**: {config.n_head}\n"
             f"- **Vocabulary size**: {config.vocab_size}")

    st.markdown("---")
    st.subheader("💬 Prompt & Generate Text")

    prompt = st.text_area("📝 Write your prompt here", value="Once upon a time", key="tiny_llm_prompt")
    length = st.slider("Max length", min_value=20, max_value=200, value=50, step=10, key="tiny_llm_length")
    if st.button("Generate Text", key="tiny_llm_button"):
        inputs = tokenizer(prompt, return_tensors="pt")
        outputs = model.generate(inputs.input_ids, max_length=inputs.input_ids.shape[1] + length, do_sample=True, top_p=0.9)
        gen = tokenizer.decode(outputs[0], skip_special_tokens=True)
        st.write("**Generated Text:**")
        st.write(gen)

    st.markdown("---")
    st.caption("This toy model (GPT‑2) simulates a small decoder‑only LLM with transformer internals.")


elif task == "Random Predictor":
    import random
    import numpy as np
    import pandas as pd
    import streamlit as st
    from matplotlib import pyplot as plt
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
    st.title("Seat Selector Dashboard")
    # ------------------------------- Seat-map constants ----------------------------
    ROWS = 15
    SEATS_PER_SIDE = 14
    TOTAL_SEATS = ROWS * SEATS_PER_SIDE * 2

    def seat_code(side: str, row: int, num: int) -> str:
        return f"{side}{row:02d}-{num:02d}"

    def build_seat_df() -> pd.DataFrame:
        data = []
        for row in range(1, ROWS + 1):
            for num in range(1, SEATS_PER_SIDE + 1):
                data.append({"code": seat_code("L", row, num),
                            "row": row, "side": "Left"})
                data.append({"code": seat_code("R", row, num),
                            "row": row, "side": "Right"})
        return pd.DataFrame(data)

    SEAT_DF = build_seat_df()

    # ---------- Sidebar controls ---------------------------------------------------
    st.sidebar.header("Seat-map Controls")

    n_to_select = st.sidebar.number_input(
        "How many random seats to pick?",
        min_value=1, max_value=TOTAL_SEATS, value=10, step=1
    )
    pick_btn  = st.sidebar.button("Pick random seats 🎲")
    clear_btn = st.sidebar.button("Clear all selections ❌")

    for key, default in (("selected", set()), ("locate_seats", set())):
        if key not in st.session_state:
            st.session_state[key] = default

    if pick_btn:
        remaining = list(set(SEAT_DF.code) - st.session_state.selected)
        new_picks = random.sample(remaining, k=min(n_to_select, len(remaining)))
        st.session_state.selected.update(new_picks)

    if clear_btn:
        st.session_state.selected.clear()
        st.session_state.locate_seats.clear()



    # ---------- Seat-map grid (Improved Layout) ----------
    st.subheader("Seat Map Layout")

    grid_cols = st.columns([1, 0.2, 1])  # Left | space | Right

    with grid_cols[0]:
        st.markdown("#### 🎭 Left Side")
        for row in range(1, ROWS + 1):
            seat_row = ""
            for num in range(1, SEATS_PER_SIDE + 1):
                code = seat_code("L", row, num)
                icon = "📍" if code in st.session_state.locate_seats else \
                    "💺" if code in st.session_state.selected else "▫️"
                seat_row += f"{icon} "
            st.markdown(f"Row {row:02d} &nbsp;&nbsp; {seat_row}", unsafe_allow_html=True)

    with grid_cols[2]:
        st.markdown("#### 🎭 Right Side")
        for row in range(1, ROWS + 1):
            seat_row = ""
            for num in range(1, SEATS_PER_SIDE + 1):
                code = seat_code("R", row, num)
                icon = "📍" if code in st.session_state.locate_seats else \
                    "💺" if code in st.session_state.selected else "▫️"
                seat_row += f"{icon} "
            st.markdown(f"Row {row:02d} &nbsp;&nbsp; {seat_row}", unsafe_allow_html=True)

    st.markdown("---")
    st.success(f"Total selected (💺) seats: {len(st.session_state.selected)}")

    # ---------- List selected seat positions (row, col, side) ----------
    st.subheader("📋 Selected Seat Details (Row, Column, Side)")

    if st.session_state.selected:
        for code in sorted(st.session_state.selected):
            side = "Left" if code.startswith("L") else "Right"
            row = int(code[1:3])
            col = int(code[-2:])
            st.write(f"💺 Seat `{code}` → Row: {row}, Column: {col}, Side: {side}")
    else:
        st.write("No seats selected yet.")
