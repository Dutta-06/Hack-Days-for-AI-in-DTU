import streamlit as st
import cv2
import threading
import queue
import json
import time
from ultralytics import YOLO
import numpy as np

# --- THIS IS THE FIRST PART OF THE FIX ---
# We must import the specific error to catch it
from streamlit.runtime.media_file_storage import MediaFileStorageError

# Import our agent and tool functions
import agent
import tools

# Import the sentinel function from its file
from sentinelagent import sentinel

# --- Configuration ---
st.set_page_config(page_title="Agentic Surveillance PoC", layout="wide")

VIDEO_FEEDS = {
    "London (Cam 01)": "data\\british_highway_traffic.mp4",
    "Restricted Area (Cam 02)": "data\\dhaka_traffic.mp4",
    "Poor Quality (Cam 03)": "data\\road_trafifc.mp4",
    "Office Hall (Cam 04)": "data\\traffic_video.mp4", 
}

# --- Session State (App Memory) ---
if 'log_messages' not in st.session_state:
    st.session_state.log_messages = []
if 'current_policy' not in st.session_state:
    st.session_state.current_policy = "Default policy: Alert on person in cam_03 after 1 PM. Ignore 'black' uniforms."
if 'system_knowledge' not in st.session_state:
    st.session_state.system_knowledge = {
        "cam_01": "London",
        "cam_02": "Dhaka",
        "cam_03": "Road",
        "cam_04": "Highway"
    }
if 'event_triggered' not in st.session_state:
    st.session_state.event_triggered = {
        "cam_01": False,
        "cam_02": False,
        "cam_03": False,
        "cam_04": False
    }

def add_log(message):
    st.session_state.log_messages.insert(0, f"{time.strftime('%H:%M:%S')} - {message}")

# --- Sidebar (Control Panel) ---
st.sidebar.title("👮 Control Agent (Planner)")
st.sidebar.info("Define the high-level policy for the agent.")

policy_text = st.sidebar.text_area("Enter Policy:", st.session_state.current_policy, height=200)
if st.sidebar.button("Update Policy"):
    st.session_state.current_policy = policy_text
    st.sidebar.success("Policy Updated!")
    add_log(f"POLICY UPDATED: {policy_text}")

if st.sidebar.button("Reset Demo (Allow Re-trigger)"):
    for cam in st.session_state.event_triggered:
        st.session_state.event_triggered[cam] = False
    add_log("--- DEMO RESET --- All alerts re-enabled.")

st.sidebar.header("System Knowledge (Cam Map)")
st.sidebar.json(st.session_state.system_knowledge)

# --- Main UI (Video Feeds & Log) ---
st.title("👁️ Agentic Surveillance PoC (Reason-Act Model)")
col1, col2 = st.columns(2)

with col1:
    st.header("Video Feeds")
    placeholders = [st.empty() for _ in VIDEO_FEEDS] 
with col2:
    st.header("Coordinator Log")
    log_placeholder = st.empty()

# --- Sentinel Threads & Queues ---
# We check if sentinels are already running to prevent duplicates on rerun
if 'sentinels_started' not in st.session_state:
    st.session_state.sentinels_started = False
    
if 'event_queue' not in st.session_state:
    st.session_state.event_queue = queue.Queue()

if not st.session_state.sentinels_started:
    sentinel_model = YOLO("yolov8n.pt") # Load model once
    
    # --- Model Warmup ---
    add_log("Warming up AI model... (this may take a moment)")
    dummy_frame = np.zeros((640, 480, 3), dtype=np.uint8)
    try:
        sentinel_model(dummy_frame, verbose=False)
        add_log("Model warmup complete. Starting sentinels.")
    except Exception as e:
        st.error(f"Error during model warmup: {e}")
        add_log("ERROR: Could not warm up model.")

    # --- Start Sentinel Threads ---
    for i, (cam_name, cam_path) in enumerate(VIDEO_FEEDS.items()):
        cam_id = f"cam_0{i+1}"
        thread = threading.Thread(
            target=sentinel,
            args=(cam_id, sentinel_model, cam_path, st.session_state.event_queue),
            daemon=True
        )
        thread.start()
    st.session_state.sentinels_started = True

# --- The Executor Function ---
def execute_plan(plan, cam_id, frame, bbox):
    context = {}
    current_frame = frame
    
    for step in plan:
        tool_name = step.get("tool")
        params = step.get("params", {})
        add_log(f"Executor: Running tool '{tool_name}' with params: {params}")
        
        try:
            if tool_name == "time_check":
                result = tools.time_check()
            elif tool_name == "check_uniform":
                result = tools.check_uniform(current_frame, bbox, **params)
            elif tool_name == "check_posture":
                result = tools.check_posture(bbox, **params)
            elif tool_name == "enhance_frame":
                result = tools.enhance_frame(current_frame, **params)
                current_frame = result.get("new_frame", current_frame)
                result.pop("new_frame", None) # Pop the ndarray
            else:
                add_log(f"Executor: Unknown tool '{tool_name}'")
                continue
            
            context.update(result)
            log_result = str(result)
            if len(log_result) > 100: log_result = log_result[:100] + "..."
            add_log(f"Executor: ...Result: {log_result}")

        except Exception as e:
            add_log(f"ERROR running tool {tool_name}: {e}")
    return context

# --- Main Render Loop (The "Executor" Loop) ---
video_caps = [cv2.VideoCapture(path) for path in VIDEO_FEEDS.values()]
frame_buffer = {} 

while True:
    # 1. Display video feeds
    for i, cap in enumerate(video_caps):
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
            if not ret:
                continue
        
        frame_buffer[f"cam_0{i+1}"] = frame 
        
        # --- THIS IS THE SECOND PART OF THE FIX ---
        # We wrap the .image() call in the try/except block
        try:
            placeholders[i].image(frame, channels="BGR", caption=list(VIDEO_FEEDS.keys())[i])
        except MediaFileStorageError:
            # This error happens on a fast re-run (like changing policy).
            # We can safely ignore it, as the next frame will draw.
            pass
        # --- END OF FIX ---
    
    # 2. Process the Event Queue
    if not st.session_state.event_queue.empty():
        event = st.session_state.event_queue.get() 
        cam_id = event["cam_id"]

        if not st.session_state.event_triggered[cam_id]:
            
            st.session_state.event_triggered[cam_id] = True
            add_log("="*30)
            add_log(f"EVENT: Person on {cam_id}. Running ONE-TIME check...")

            bbox = event["bbox"]
            frame = frame_buffer.get(cam_id)
            if frame is None:
                continue
            
            try:
                policy = st.session_state.current_policy
                cam_location = cam_id
                
                # --- PHASE 1: Get the Fact-Finding Plan ---
                fact_plan_json = agent.get_fact_finding_plan(policy, cam_location)
                fact_plan = json.loads(fact_plan_json)
                
                # --- PHASE 2: Execute the Fact-Finding Plan ---
                if fact_plan:
                    context = execute_plan(fact_plan, cam_id, frame, bbox)
                else:
                    context = {}
                
                # --- PHASE 3: Get the Final Decision ---
                add_log(f"Executor: Asking Planner for final decision with context: {context}")
                final_plan_json = agent.get_final_decision(policy, cam_location, context)
                final_plan = json.loads(final_plan_json)

                # --- PHASE 4: Execute the Final Action Plan ---
                if final_plan:
                    for step in final_plan:
                        if step.get("tool") == "sound_alarm":
                            msg = step.get("message", "ALERT!")
                            add_log(f"!!! ALARM on {cam_id}: {msg} !!!")
                else:
                    add_log("Executor: Planner decided no action is needed.")
            
            except Exception as e:
                add_log(f"ERROR in Planner-Executor loop: {e}")
                st.session_state.event_triggered[cam_id] = False
        
        else:
            pass # Event already triggered, ignore.

    # Update log UI
    all_logs = "\n".join(st.session_state.log_messages[:15])
    log_placeholder.code(all_logs, height=500)
    
    time.sleep(0.01) # Keep Streamlit responsive