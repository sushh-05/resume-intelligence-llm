import json
import re
import requests
import streamlit as st


# Helper function to extract and parse JSON from raw LLM output text
def extract_json_from_response(raw_response):
    if isinstance(raw_response, dict):
        if "candidate_name" in raw_response:
            return raw_response
        if "data" in raw_response and isinstance(raw_response["data"], dict):
            return raw_response["data"]
        if "result" in raw_response:
            return extract_json_from_response(raw_response["result"])

    if isinstance(raw_response, str):
        # First try direct parsing
        try:
            return json.loads(raw_response)
        except Exception:
            pass

        # Regex search for JSON object inside model output text
        match = re.search(r"\{.*\}", raw_response, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                pass

    return {}


# Streamlit Page Config
st.set_page_config(
    page_title="Resume Intelligence LLM",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Resume Intelligence LLM Platform")
st.caption("Powered by Domain-Specific Fine-Tuned Open-Source Model (Qwen2.5)")
st.markdown("---")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📥 Input Resume Text")

    default_text = """Avery Johnson
Email: avery.johnson@example.com
Phone: +1 555-0107
Location: Bengaluru
Current Role: Data Scientist
Experience: 2 years
Skills: Python, Pandas, SQL, Scikit-learn, PyTorch
Education: B.Tech Computer Science, National Institute of Technology, 2012
Certification: AWS Certified Cloud Practitioner
Work: TechNova 100 | Data Scientist | 2021-01 to Present
Highlights: Built and maintained production-grade APIs, Collaborated with cross-functional teams"""

    resume_input = st.text_area(
        "Paste raw unstructured resume text here:",
        value=default_text,
        height=350,
    )
    parse_button = st.button(
        "🚀 Parse Resume with AI", type="primary", use_container_width=True
    )

with col2:
    st.subheader("🎯 Parsed Structured Output")

    if parse_button:
        if not resume_input.strip():
            st.warning("Please paste some resume text first!")
        else:
            with st.spinner(
                "Processing on Colab T4 GPU via Fine-Tuned Qwen2.5..."
            ):
                try:
                    # Update with your active Cloudflare URL if it changes
                    url = "https://obtain-controlling-tamil-ecommerce.trycloudflare.com/parse"

                    response = requests.post(
                        url, json={"raw_text": resume_input}, timeout=90
                    )

                    if response.status_code == 200:
                        raw_payload = response.json()

                        # Extract JSON structure from model text
                        parsed_data = extract_json_from_response(raw_payload)

                        st.success("Parsing Successful!")

                        # Display Metric Cards
                        # Updated Metric Cards with Key Fallbacks
                        m1, m2 = st.columns(2)
                        candidate_name = parsed_data.get("candidate_name") or parsed_data.get("name") or "N/A"
                        location_val = parsed_data.get("location") or parsed_data.get("current_city") or parsed_data.get("city") or "N/A"

                        m1.metric("Candidate Name", candidate_name)
                        m2.metric("Location", location_val)

                        m3, m4 = st.columns(2)
                        email_val = parsed_data.get("email") or parsed_data.get("mail_id") or parsed_data.get("mail") or "N/A"
                        phone_val = parsed_data.get("phone") or parsed_data.get("phone_num") or parsed_data.get("phone_number") or "N/A"

                        m3.metric("Email", email_val)
                        m4.metric("Phone", phone_val)

                        st.markdown("### 🛠 Skills Extracted")
                        skills = (
                            parsed_data.get("skills") or 
                            parsed_data.get("core_technical_competencies") or 
                            parsed_data.get("tools_used") or 
                            []
                        )
                        if isinstance(skills, list) and len(skills) > 0:
                            st.write(" ".join([f"`{s}`" for s in skills]))
                        elif isinstance(skills, str) and skills:
                            st.write(f"`{skills}`")
                        else:
                            st.write("No skills detected.")

                        st.markdown("### 📊 Extracted JSON Schema")
                        st.json(parsed_data)

                        with st.expander("🔍 View Raw API Payload from Colab"):
                            st.json(raw_payload)

                    else:
                        st.error(
                            f"API Error: {response.status_code} - {response.text}"
                        )

                except requests.exceptions.ReadTimeout:
                    st.error(
                        "⏰ GPU generation timed out. Google Colab took longer than 90 seconds to respond. Please try submitting again."
                    )
                except requests.exceptions.ConnectionError:
                    st.error(
                        "❌ Connection failed. Check if Cloudflare Tunnel in Colab is still running!"
                    )
                except Exception as e:
                    st.error(f"⚠️ Unexpected error: {str(e)}")
    else:
        st.info(
            "Paste a resume on the left and click **Parse Resume with AI** to display structured candidate details."
        )