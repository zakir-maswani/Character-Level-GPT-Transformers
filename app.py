import math
import os

import streamlit as st

from gpt_model import CharGPT

st.set_page_config(page_title="Shakespeare GPT", page_icon="🎭", layout="centered")
st.title("🎭 Shakespeare GPT")
st.caption("A character-level GPT (decoder-only Transformer) trained from scratch on Tiny Shakespeare.")

CHECKPOINT = os.environ.get("GPT_CHECKPOINT", "gpt_shakespeare.pt")


@st.cache_resource(show_spinner="Loading the model ...")
def load_model(path):
    return CharGPT(path)


if not os.path.exists(CHECKPOINT):
    st.error(f"`{CHECKPOINT}` was not found. Run the notebook first (it saves this file) "
             "and put it in the same folder as `app.py`.")
    st.stop()

gpt = load_model(CHECKPOINT)


with st.sidebar:
    st.header("Settings")
    max_new_tokens = st.slider("Characters to generate", 50, 2000, 500, step=50)
    temperature = st.slider("Temperature", 0.1, 1.5, 0.8, step=0.05,
                            help="Low = safer and more repetitive. High = more random and creative.")
    top_k = st.slider("Top-k (0 = off)", 0, len(gpt.chars), 0,
                      help="Only choose among the k most likely next characters.")
    seed = st.number_input("Random seed (-1 = different every time)", value=-1, step=1)

    st.divider()
    st.subheader("Model")
    i = gpt.info
    st.write(f"Parameters: **{i['params'] / 1e6:.2f} M**")
    st.write(f"Context length: **{i['block_size']}** characters")
    if i.get("val_loss") is not None:
        st.write(f"Validation loss: **{i['val_loss']:.3f}** (perplexity {math.exp(i['val_loss']):.1f})")


prompt = st.text_area("Start of the text (optional)", value="ROMEO:", height=100,
                      help="The model continues this text. Leave empty to let it start from scratch.")

_, unknown = gpt.encode_prompt(prompt)
if unknown:
    st.warning("These characters never appeared in the training text and will be ignored: "
               + " ".join(repr(c) for c in unknown))

if st.button("Generate", type="primary", use_container_width=True):
    st.subheader("Output")
    with st.container(border=True):
        placeholder = st.empty()
        text = ""
        for ch in gpt.stream(prompt, max_new_tokens, temperature, top_k or None,
                             None if seed < 0 else int(seed)):
            text += ch
            placeholder.text(prompt + text)          # monospace, keeps line breaks
    st.download_button("Download text", prompt + text, file_name="shakespeare_gpt.txt")

st.caption("The model has only ~0.2 M parameters, so the text will look like Shakespeare but will not make sense.")
