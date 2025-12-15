import os
import io
import sys
import json
import shutil
import platform
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI


# ----------------------------
# Config / Clients
# ----------------------------
load_dotenv(override=True)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# NOTE: These model names must match the provider you call them with.
MODELS = [
    "gemini-2.5-pro",
    "openai/gpt-oss-120b",
    "qwen/qwen3-coder:free",
]

CLIENTS: Dict[str, OpenAI] = {
    "gemini-2.5-pro": OpenAI(api_key=GOOGLE_API_KEY, base_url=GEMINI_BASE_URL),
    "openai/gpt-oss-120b": OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL),
    "qwen/qwen3-coder:free": OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL),
}

# ----------------------------
# Helpers
# ----------------------------
def get_system_info() -> str:
    info = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }
    return json.dumps(info, indent=2)


def run_python(code: str) -> str:
    """Runs Python code and captures stdout. This is unsafe for untrusted code."""
    globals_dict = {"__builtins__": __builtins__}
    buffer = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buffer
    try:
        exec(code, globals_dict)
        return buffer.getvalue()
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"
    finally:
        sys.stdout = old_stdout


@dataclass
class Toolchain:
    language: str
    extension: str
    compiler_name: str
    compile_cmd: list
    run_cmd: list


def detect_toolchain(language: str, workdir: str) -> Toolchain:
    is_windows = (os.name == "nt")

    if language == "Rust":
        rustc = shutil.which("rustc")
        if not rustc:
            raise RuntimeError("Rust compiler not found. Install Rust (rustc) and ensure it's on PATH.")
        exe = os.path.join(workdir, "main.exe" if is_windows else "main")
        compile_cmd = [rustc, os.path.join(workdir, "main.rs"), "-O", "-o", exe]
        run_cmd = [exe]
        return Toolchain("Rust", "rs", "rustc", compile_cmd, run_cmd)

    # C++
    if language == "C++":
        # Prefer g++/clang++ if available
        gpp = shutil.which("g++")
        clangpp = shutil.which("clang++")
        cl = shutil.which("cl")  # MSVC - works only if you launch from Dev Cmd Prompt

        src = os.path.join(workdir, "main.cpp")

        if gpp or clangpp:
            cxx = gpp or clangpp
            exe = os.path.join(workdir, "main.exe" if is_windows else "main")
            compile_cmd = [
                cxx,
                src,
                "-O3",
                "-std=c++20",
                "-march=native",
                "-o",
                exe,
            ]
            run_cmd = [exe]
            return Toolchain("C++", "cpp", os.path.basename(cxx), compile_cmd, run_cmd)

        if cl:
            # MSVC builds in current directory; needs correct env vars set.
            # We'll compile in workdir and output main.exe
            exe = os.path.join(workdir, "main.exe")
            # /O2 = optimize, /std:c++20, /EHsc typical
            compile_cmd = ["cl", "/nologo", "/O2", "/std:c++20", "/EHsc", src, f"/Fe:{exe}"]
            run_cmd = [exe]
            return Toolchain("C++", "cpp", "cl", compile_cmd, run_cmd)

        raise RuntimeError(
            "No C++ compiler found. Install g++ (MinGW-w64) or clang++, or run Streamlit from an MSVC Developer Command Prompt."
        )

    raise ValueError("Unsupported language")


def write_output(workdir: str, extension: str, code: str) -> str:
    path = os.path.join(workdir, f"main.{extension}")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    return path


def compile_and_run(workdir: str, toolchain: Toolchain, code: str) -> Tuple[str, str]:
    """Returns (stdout, stderr_or_errors)."""
    write_output(workdir, toolchain.extension, code)

    try:
        comp = subprocess.run(
            toolchain.compile_cmd,
            cwd=workdir,
            check=True,
            text=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as e:
        err = (e.stdout or "") + "\n" + (e.stderr or "")
        return "", f"Compile failed ({toolchain.compiler_name}):\n{err}".strip()

    try:
        runr = subprocess.run(
            toolchain.run_cmd,
            cwd=workdir,
            check=True,
            text=True,
            capture_output=True,
        )
        return runr.stdout, ""
    except subprocess.CalledProcessError as e:
        err = (e.stdout or "") + "\n" + (e.stderr or "")
        return "", f"Run failed:\n{err}".strip()


def build_system_prompt(language: str) -> str:
    return f"""
You convert Python code into high-performance {language} code.

Rules:
- Output ONLY valid {language} source code. No markdown fences. No explanations.
- Preserve program behavior and output exactly.
- Prefer fastest implementation and safe standard libraries.
- If input Python uses stdin/stdout, implement the same I/O approach.
""".strip()


def build_user_prompt(language: str, system_info: str, compile_cmd: list, python_code: str) -> str:
    return f"""
Port this Python to {language}, fastest possible, identical output.

System info:
{system_info}

The code will be compiled/executed with:
compile: {compile_cmd}

Python to port:
{python_code}
""".strip()


def call_llm(model: str, language: str, python_code: str, system_info: str, compile_cmd: list) -> str:
    client = CLIENTS.get(model)
    if client is None:
        raise RuntimeError(f"No client configured for model: {model}")

    # Make sure the key exists for the selected provider
    if "gemini" in model and not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY missing in .env")
    if model == "openai/gpt-oss-120b" and not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY missing in .env")
    if model.startswith("qwen/") and not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY missing in .env")

    messages = [
        {"role": "system", "content": build_system_prompt(language)},
        {"role": "user", "content": build_user_prompt(language, system_info, compile_cmd, python_code)},
    ]

    # Some providers reject unknown params; keep it minimal.
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
    )

    out = resp.choices[0].message.content or ""
    # Strip accidental fences if the model ignores instructions
    out = out.replace("```cpp", "").replace("```rust", "").replace("```", "").strip()
    return out


# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Python → Rust/C++ Converter", layout="wide")

st.title("Python → Rust/C++ (compile + run)")

with st.sidebar:
    st.subheader("Provider / Model")
    model = st.selectbox("Model", MODELS, index=0)

    st.subheader("Target")
    language = st.selectbox("Language", ["Rust", "C++"], index=0)

    st.subheader("Safety")
    st.caption("This app executes code locally (Python + compiled output). Do NOT run untrusted code.")

system_info = get_system_info()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Python input")
    python_code = st.text_area(
        "Paste Python here",
        height=320,
        value='print("hello")\n',
    )

    py_run = st.button("Run Python", type="secondary")
    if py_run:
        py_out = run_python(python_code)
        st.code(py_out, language="text")

with col2:
    st.subheader("Ported output + execution")
    st.caption(f"System info:\n{system_info}")

    # --- Session state ---
    if "ported_code" not in st.session_state:
        st.session_state.ported_code = ""
    if "ported_lang" not in st.session_state:
        st.session_state.ported_lang = ""
    if "last_model" not in st.session_state:
        st.session_state.last_model = ""

    # --- Step 1: Convert only ---
    convert_only = st.button("Convert (show code only)", type="primary")

    if convert_only:
        try:
            # create a temp dir only to build a realistic compile cmd for prompting
            with tempfile.TemporaryDirectory() as workdir:
                toolchain_for_prompt = detect_toolchain(language, workdir) if language in ["Rust", "C++"] else None
                compile_cmd_for_prompt = toolchain_for_prompt.compile_cmd if toolchain_for_prompt else ["<not available>"]

            ported = call_llm(
                model=model,
                language=language,
                python_code=python_code,
                system_info=system_info,
                compile_cmd=compile_cmd_for_prompt,
            )

            st.session_state.ported_code = ported
            st.session_state.ported_lang = language
            st.session_state.last_model = model

        except Exception as e:
            # IMPORTANT: conversion should still work even if compiler is missing.
            # If detect_toolchain fails (no compiler), just prompt without compile cmd.
            try:
                ported = call_llm(
                    model=model,
                    language=language,
                    python_code=python_code,
                    system_info=system_info,
                    compile_cmd=["<compiler not installed yet>"],
                )
                st.session_state.ported_code = ported
                st.session_state.ported_lang = language
                st.session_state.last_model = model
            except Exception as e2:
                st.error(f"LLM call failed: {e2}")
                st.stop()

    # --- Always show generated code if present ---
    if st.session_state.ported_code.strip():
        st.subheader(f"Generated {st.session_state.ported_lang} code")
        st.code(
            st.session_state.ported_code,
            language=("rust" if st.session_state.ported_lang == "Rust" else "cpp"),
        )
    else:
        st.info("Click **Convert (show code only)** to generate code first.")

    # --- Step 2: Compile + Run (only if code exists) ---
    can_run = bool(st.session_state.ported_code.strip())
    compile_run = st.button("Compile + Run", disabled=not can_run)

    if compile_run:
        with tempfile.TemporaryDirectory() as workdir:
            try:
                toolchain = detect_toolchain(st.session_state.ported_lang, workdir)
            except Exception as e:
                st.error(str(e))
                st.stop()

            stdout, err = compile_and_run(workdir, toolchain, st.session_state.ported_code)

            st.subheader("Compile + run result")
            if err:
                st.error(err)
            else:
                st.code(stdout, language="text")

            # Optional: compare against Python output
            st.subheader("Output compare")
            py_out = run_python(python_code)
            same = (py_out == stdout) if not err else False
            st.write(f"Match: {'✅' if same else '❌'}")
            if not same:
                st.write("Python output:")
                st.code(py_out, language="text")
                if not err:
                    st.write(f"{st.session_state.ported_lang} output:")
                    st.code(stdout, language="text")
