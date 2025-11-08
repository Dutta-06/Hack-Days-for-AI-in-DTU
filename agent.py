import streamlit as st
import google.generativeai as genai
import re
import json

# --- Configure the LLM ---
try:
    # Use Streamlit's secrets for security
    genai.configure(api_key='AIzaSyCVqEn9z_P4oKt5tUOhR_20CZvQgsIxkQo')
    # Use a stable, widely available model
    model = genai.GenerativeModel('gemini-2.5-flash') 
except Exception:
    st.error("Please add your GEMINI_API_KEY to Streamlit's secrets!")
    model = None

# --- List of all available tools ---
# This "teaches" the agent what its capabilities are.
TOOL_LIST = """
1.  time_check() -> {"current_hour": <number>}
2.  check_uniform(frame, bbox, color_name) -> {"uniform_color_match": true | false, "checked_color": <string>}
3.  check_posture(bbox) -> {"posture": "upright" | "fallen"}
4.  enhance_frame(frame) -> {"new_frame": ...}
"""

def get_fact_finding_plan(policy, cam_location):
    """
    PHASE 1: Decides what tools to run to get information.
    """
    if not model: 
        return "[]"

    prompt = f"""
    You are a surveillance system Planner. Your job is to create a fact-finding plan.
    A user policy is given. An event has just occurred at: {cam_location}.
    
    Look at the policy and decide which tools are needed to get the facts.
    
    Available Tools:
    {TOOL_LIST}

    - If the policy is about "time", "after 1 PM", "before 10 AM", etc., you need "time_check".
    - If the policy is about "uniforms" (e.g., "red uniform", "blue staff"), you
      MUST use the "check_uniform" tool and pass the color as a parameter.
      Valid colors: "red", "blue", "black", "green", "white".
    - If the policy is about "medical" or "fallen", you need "check_posture".
    - If the policy mentions enhancing a "poor quality" feed, you need "enhance_frame".
    
    Policy: "{policy}"
    
    Example 1:
    Policy: "Alert on cam 2 after 1 PM, but ignore black security staff."
    Reasoning: I need to check the time and the uniform color. The color is "black".
    Output: [
        {{"tool": "time_check"}},
        {{"tool": "check_uniform", "params": {{"color_name": "black"}}}}
    ]
    
    Example 2:
    Policy: "Monitor for medical emergencies. Also, alert if you see anyone in a green uniform."
    Reasoning: I need to check for posture (medical) and for a "green" uniform.
    Output: [
        {{"tool": "check_posture"}},
        {{"tool": "check_uniform", "params": {{"color_name": "green"}}}}
    ]

    Example 3:
    Policy: "Alert if anyone is in the lab. It's a low-quality feed, so enhance it first."
    Reasoning: I need to enhance the frame.
    Output: [
        {{"tool": "enhance_frame"}}
    ]
    
    Policy: "{policy}"
    Output:
    """
    
    response = model.generate_content(prompt)
    return extract_json(response.text)

def get_final_decision(policy, cam_location, context):
    """
    PHASE 3: Makes the final decision (e.g., sound alarm)
    based on the facts (context) gathered by the tools.
    """
    if not model: 
        return "[]"

    # --- THIS IS THE UPDATED, SIMPLIFIED PROMPT ---
    # It now uses raw cam_ids (e.g., "cam_02") for location,
    # which is less ambiguous for the LLM.
    prompt = f"""
    You are a surveillance system Decider.
    You must decide the final action based on the policy and the facts.
    Remember that 1 PM is 13, 5 PM is 17, etc.
    
    Policy: "{policy}"
    Event Location: "{cam_location}"
    Facts (Context): {json.dumps(context)}
    
    Your only available action is:
    sound_alarm(cam_id, message)
    
    --- YOUR REASONING MUST FOLLOW THESE STEPS ---
    1.  **Check Location:** Does the `Policy` text contain a location (e.g., "cam_02", "cam_03")?
    2.  **If YES:** Does the policy's location (e.g., "cam_03") match the `Event Location` (e.g., "cam_03")?
    3.  **If NO (mismatch):** The policy does not apply to this event. Stop. Output [].
    4.  **If YES (match):** The policy applies. Proceed to check other conditions.
    5.  **Check Conditions:** Do the `Facts` meet all the policy's conditions (e.g., `current_hour > 13`)?
    6.  **Check Exceptions:** Do the `Facts` meet any exceptions (e.g., `ignore "black" uniform`)?
    7.  **Final Decision:** If all conditions are met AND no exceptions apply, sound the alarm. Otherwise, output [].
    
    --- EXAMPLES ---
    
    Policy: "Alert on cam_02 after 1 PM, but ignore black security staff."
    Event Location: "cam_02"
    Facts (Context): {{"current_hour": 14, "uniform_color_match": false, "checked_color": "black"}}
    Reasoning:
    1.  **Check Location:** Policy "cam_02" matches Event "cam_02". Match.
    2.  **Check Conditions:** time > 13 (14 > 13). Match.
    3.  **Check Exceptions:** ignore "black" (match is 'false'). Exception not met.
    4.  **Final Decision:** Conditions met.
    Output: [
        {{"tool": "sound_alarm", "cam_id": "cam_02", "message": "After-hours alert. Non-black uniform."}}
    ]

    Policy: "Alert on cam_02 after 1 PM, but ignore black security staff."
    Event Location: "cam_01"
    Facts (Context): {{"current_hour": 15}}
    Reasoning:
    1.  **Check Location:** Policy "cam_02" does NOT match Event "cam_01". No match.
    2.  **Final Decision:** Policy does not apply.
    Output: []

    Policy: "Alert on cam_03 after 1 PM."
    Event Location: "cam_02"
    Facts (Context): {{"current_hour": 15}}
    Reasoning:
    1.  **Check Location:** Policy "cam_03" does NOT match Event "cam_02". No match.
    2.  **Final Decision:** Policy does not apply.
    Output: []

    Policy: "Alert on cam_03 after 1 PM."
    Event Location: "cam_03"
    Facts (Context): {{"current_hour": 15}}
    Reasoning:
    1.  **Check Location:** Policy "cam_03" matches Event "cam_03". Match.
    2.  **Check Conditions:** time > 13 (15 > 13). Match.
    3.  **Check Exceptions:** None.
    4.  **Final Decision:** Conditions met.
    Output: [
        {{"tool": "sound_alarm", "cam_id": "cam_03", "message": "After-hours alert."}}
    ]
    ---
    
    Policy: "{policy}"
    Event Location: "{cam_location}"
    Facts (Context): {json.dumps(context)}
    Reasoning:
    Output:
    """
    
    response = model.generate_content(prompt)
    return extract_json(response.text)


# --- THIS IS THE FIXED FUNCTION ---
def extract_json(text):
    """
    Helper to clean the LLM's JSON output.
    It finds the *last* JSON list (e.g., []) in the text.
    """
    # Find the string "Output:" and search for the JSON *after* that.
    # This avoids grabbing any brackets [ ] from the reasoning.
    output_marker = text.rfind("Output:")
    if output_marker == -1:
        # Fallback: search the whole text if "Output:" isn't found
        search_area = text
    else:
        search_area = text[output_marker:]

    # Find the first `[` in the search area
    match = re.search(r'\[.*\]', search_area, re.DOTALL)
    
    if match:
        return match.group(0)
    else:
        # Fallback in case of an error
        return "[]"