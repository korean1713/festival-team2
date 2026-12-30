import os
import re
import io
import json
import time
import tempfile
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import requests
import streamlit as st
from pypdf import PdfReader
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

st.set_page_config(page_title="미팅 자동 정리 & 전용 AI 허브", page_icon="📊", layout="wide")
st.title("📊 미팅·문서 정밀 분석 & 행사 전용 AI 허브")

FESTIVALS = [
    "부산밀페스티벌",
    "부산바다축제",
    "다대포선셋영화축제",
    "부산불꽃축제",
    "세븐브릿지투어",
    "공통_팀업무",
]

WORK_CATEGORIES = [
    "기획·프로그램",
    "예산·계약·입찰",
    "홍보·마케팅",
    "협찬·대외협력",
    "안전·현장운영",
    "인허가·행정",
    "기타",
]

KNOWLEDGE_DIR = Path("knowledge")
KNOWLEDGE_DIR.mkdir(exist_ok=True)


def get_knowledge_path(festival: str) -> Path:
    return KNOWLEDGE_DIR / f"{festival}.md"


def load_knowledge(festival: str) -> str:
    p = get_knowledge_path(festival)
    return p.read_text(encoding="utf-8") if p.exists() else ""


def save_knowledge(festival: str, content: str):
    get_knowledge_path(festival).write_text(content, encoding="utf-8")


# --- 사이드바 설정 ---
with st.sidebar:
    st.header("⚙️ 연동 및 속도 설정")
    speed_mode = st.radio(
        "분석 속도 모드",
        ["⚡ 고속 모드 (Flash · 3~5배 빠름)", "🧠 정밀 모드 (Pro · 느리지만 깊음)"],
        index=0,
    )
    is_fast = speed_mode.startswith("⚡")

    st.divider()
    gemini_key = st.text_input("Gemini API Key", value=os.getenv("GEMINI_API_KEY", ""), type="password")
    webhook_url = st.text_input("Apps Script 웹 앱 URL", value=os.getenv("APPS_SCRIPT_URL", ""))
    webhook_secret = st.text_input("웹훅 보안 키", value=os.getenv("APPS_SCRIPT_SECRET", "team-bfo-2027"), type="password")
    author_name = st.text_input("등록자 이름", value=os.getenv("DEFAULT_AUTHOR", ""))

    st.divider()
    st.caption("개인용 선택 연동")
    todoist_token = st.text_input("Todoist API Token (선택)", value=os.getenv("TODOIST_API_TOKEN", ""), type="password")


@st.cache_data(ttl=3600, show_spinner=False)
def get_ranked_models(api_key: str, fast_first: bool) -> list[str]:
    """속도 모드에 따라 Flash 우선 또는 Pro 우선으로 모델 자동 정렬"""
    client = genai.Client(api_key=api_key)
    excluded = ("embedding", "imagen", "veo", "tts", "audio", "robotics", "computer", "vision", "aqa", "bisociative")
    candidates = []
    try:
        for m in client.models.list():
            name = (m.name or "").replace("models/", "")
            low = name.lower()
            if not low.startswith("gemini-") or any(x in low for x in excluded):
                continue
            ver_match = re.search(r"gemini-(\d+(?:\.\d+)?)", low)
            ver = float(ver_match.group(1)) if ver_match else 1.0

            if fast_first:
                # 고속 모드: 일반 Flash > Lite > Pro
                if "flash" in low and "lite" not in low:
                    tier = 3
                elif "lite" in low:
                    tier = 2
                elif "pro" in low:
                    tier = 1
                else:
                    tier = 0
            else:
                # 정밀 모드: Pro > 일반 Flash > Lite
                if "pro" in low:
                    tier = 3
                elif "flash" in low and "lite" not in low:
                    tier = 2
                elif "lite" in low:
                    tier = 1
                else:
                    tier = 0

            stable = 0 if any(k in low for k in ("exp", "preview", "001", "002")) else 1
            candidates.append(((tier, ver, stable), name))
    except Exception:
        pass

    candidates.sort(key=lambda x: x[0], reverse=True)
    ranked = [name for _, name in candidates]
    fallbacks = (
        ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-pro"]
        if fast_first
        else ["gemini-3.5-pro", "gemini-2.5-pro", "gemini-3.5-flash", "gemini-3.5-flash-lite"]
    )
    for fb in fallbacks:
        if fb not in ranked:
            ranked.append(fb)
    return ranked[:5]


def call_with_fallback(client, model_candidates, contents, config=None):
    last_err = None
    for model_id in model_candidates:
        for attempt in range(2):
            try:
                res = client.models.generate_content(model=model_id, contents=contents, config=config)
                return res.text, model_id
            except Exception as e:
                last_err = e
                err_str = str(e)
                if "503" in err_str and attempt == 0:
                    time.sleep(2)
                    continue
                if any(code in err_str for code in ("404", "429", "503", "NOT_FOUND", "UNAVAILABLE")):
                    break
                raise last_err
    raise last_err


def _upload_single_file(client, uf):
    suffix = Path(uf.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uf.getvalue())
        tmp_path = tmp.name
    gf = client.files.upload(file=tmp_path)
    while gf.state.name == "PROCESSING":
        time.sleep(1.0)
        gf = client.files.get(name=gf.name)
    return tmp_path, gf


def prepare_inputs_fast(client, uploaded_files):
    """PDF/TXT는 로컬에서 0.5초 만에 텍스트 추출, 음성·스캔본PDF만 병렬 업로드"""
    extracted_texts = []
    files_to_upload = []

    for uf in uploaded_files:
        ext = Path(uf.name).suffix.lower()
        if ext == ".txt":
            text = uf.getvalue().decode("utf-8", errors="ignore").strip()
            extracted_texts.append(f"### [문서: {uf.name}]\n{text}")
        elif ext == ".pdf":
            try:
                reader = PdfReader(io.BytesIO(uf.getvalue()))
                pages = [page.extract_text() or "" for page in reader.pages]
                full_text = "\n".join(pages).strip()
                # 텍스트가 충분히 추출되면 파일 업로드 생략 (초고속)
                if len(full_text) >= 100:
                    extracted_texts.append(f"### [PDF 문서: {uf.name}]\n{full_text}")
                else:
                    files_to_upload.append(uf)  # 스캔본 PDF는 멀티모달 업로드
            except Exception:
                files_to_upload.append(uf)
        else:
            files_to_upload.append(uf)  # 음성 파일

    tmp_paths, g_files = [], []
    if files_to_upload:
        with ThreadPoolExecutor(max_workers=min(4, len(files_to_upload))) as executor:
            results = list(executor.map(lambda uf: _upload_single_file(client, uf), files_to_upload))
        for p, gf in results:
            tmp_paths.append(p)
            g_files.append(gf)

    return "\n\n".join(extracted_texts), tmp_paths, g_files


def cleanup_files(client, tmp_paths, g_files):
    def _del(gf):
        try:
            client.files.delete(name=gf.name)
        except Exception:
            pass

    if g_files:
        with ThreadPoolExecutor(max_workers=min(4, len(g_files))) as executor:
            list(executor.map(_del, g_files))
    for p in tmp_paths:
        if os.path.exists(p):
            os.remove(p)


def merge_knowledge(api_key: str, fast_first: bool, festival: str, existing_kb: str, uploaded_files: list, text_update: str):
    client = genai.Client(api_key=api_key)
    model_candidates = get_ranked_models(api_key, fast_first)
    tmp_paths, g_files = [], []

    try:
        local_text = ""
        if uploaded_files:
            local_text, tmp_paths, g_files = prepare_inputs_fast(client, uploaded_files)

        today_str = datetime.now().strftime("%Y-%m-%d")
        prompt = f"""
        당신은 '{festival}' 전담 기획 AI입니다. 오늘 날짜는 {today_str}입니다.
        아래 [기존 마스터 지식]에 [새로 제공된 자료]를 빠짐없이 반영해 최신 마스터 지식 문서를 작성하세요.

        [병합 원칙]
        1. 기존 유효한 사실은 유지하고, 변경된 일정·예산·콘텐츠·조건은 최신화한 뒤 맨 아래 '변경 이력'에 기록하세요.
        2. 구체적인 수치(예산, 일정, 장소, 규모)와 기관/업체/담당자명은 절대 생략하지 마세요.
        3. 반드시 아래 5개 고정 마크다운 섹션 구조로만 출력하세요.

        [고정 출력 구조]
        # {festival} 마스터 지식 (최종 업데이트: {today_str})
        ## 1. 행사 개요 및 핵심 일정
        ## 2. 예산 및 계약·행정 현황
        ## 3. 세부 콘텐츠 및 프로그램 구성
        ## 4. 주요 관계 기관·협력사·담당자
        ## 5. 주요 결정 및 변경 이력

        ---
        [기존 마스터 지식]
        {existing_kb if existing_kb else "(아직 학습된 지식 없음 - 최초 생성)"}

        ---
        [새로 제공된 텍스트/문서 자료]
        {text_update}
        {local_text}
        """
        contents = [*g_files, prompt] if g_files else prompt
        merged_text, used_model = call_with_fallback(client, model_candidates, contents)
        return merged_text, used_model
    finally:
        cleanup_files(client, tmp_paths, g_files)


def analyze_files_fast(api_key: str, fast_first: bool, target_festival: str, uploaded_files: list, extra_memo: str, status_box):
    client = genai.Client(api_key=api_key)
    model_candidates = get_ranked_models(api_key, fast_first)
    tmp_paths, g_files = [], []

    kb_context = ""
    if target_festival != "자동 감지":
        kb_text = load_knowledge(target_festival)
        if kb_text:
            kb_context = f"\n[참고: 기존에 학습된 '{target_festival}' 마스터 지식]\n{kb_text}\n"

    try:
        status_box.info(f"1/2 단계: 파일 {len(uploaded_files)}개 고속 전처리 중 (PDF는 로컬 즉시 추출)...")
        local_text, tmp_paths, g_files = prepare_inputs_fast(client, uploaded_files)

        today_str = datetime.now().strftime("%Y-%m-%d")
        file_names = ", ".join([uf.name for uf in uploaded_files])

        status_box.info(f"2/2 단계: AI 분석 및 구조화 중 ({'고속 모드' if fast_first else '정밀 모드'})...")
        detail_rule = (
            "핵심 안건별 논의 흐름을 간결한 불릿으로 정리"
            if fast_first
            else "시간순·안건별 전수 상세 기록(모든 금액, 날짜, 장소, 기관/업체명, 담당자, 찬반/대안)을 누락 없이 마크다운으로 작성"
        )

        prompt = f"""
        오늘 날짜는 {today_str}입니다.
        {kb_context}
        위 기존 행사 지식을 바탕으로 첨부된 파일({file_names})을 분석해 아래 JSON 형식으로만 응답하세요.

        [작성 원칙]
        1. detailed_log: {detail_rule}
        2. summary: 구체적인 수치(예산·일정), 기관/업체명, 조건을 살려 안건별 불릿(-)으로 요약.
        3. decisions: 확정된 결정 사항만 구체적으로 기재.
        4. open_issues: 미결 사항, 리스크, 추가 확인이 필요한 변수 기재.
        5. knowledge_updates: 기존 마스터 지식에 새로 반영·수정할 구체적 사실 목록.
        6. tasks: 바로 실행 가능한 단위로 쪼개어 작성.
        - festival 선택지: {FESTIVALS} (사전 지정값: {target_festival})
        - work_category 선택지: {WORK_CATEGORIES}
        - 추가 지시사항: {extra_memo if extra_memo else "없음"}

        [출력 JSON]
        {{
          "detailed_log": "마크다운 상세 기록",
          "festival": "축제명",
          "work_category": "업무 카테고리",
          "title": "핵심 주제가 드러나는 간결한 제목",
          "date": "{today_str}",
          "summary": "안건별 상세 요약 (불릿 포인트 줄바꿈 활용)",
          "decisions": ["결정 사항 1"],
          "open_issues": ["미결 사항/리스크 1"],
          "knowledge_updates": ["행사 지식에 누적할 신규/변경 정보 1"],
          "tasks": [
            {{"assignee": "담당자명 또는 미지정", "content": "구체적인 실행 항목", "due_date": "YYYY-MM-DD 또는 빈 문자열"}}
          ]
        }}

        ---
        [로컬 추출 문서 내용]
        {local_text if local_text else "(첨부된 음성/이미지 파일 참조)"}
        """
        contents = [*g_files, prompt] if g_files else prompt
        json_text, used_model = call_with_fallback(
            client,
            model_candidates,
            contents,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        result = json.loads(json_text)
        result["_used_model"] = used_model
        return result
    finally:
        cleanup_files(client, tmp_paths, g_files)


def build_obsidian_md(data: dict, selected_tasks: list) -> str:
    decisions_md = "\n".join([f"- {d}" for d in data.get("decisions", [])]) or "- 없음"
    issues_md = "\n".join([f"- {i}" for i in data.get("open_issues", [])]) or "- 없음"
    tasks_md = "\n".join([
        f"- [ ] [{t['assignee']}] {t['content']}" + (f" (마감: {t['due_date']})" if t.get("due_date") else "")
        for t in selected_tasks
    ]) or "- 없음"
    return f"""---
date: {data['date']}
festival: {data['festival']}
category: {data['work_category']}
tags:
  - meeting
---

# {data['title']}

## 📝 안건별 상세 요약
{data['summary']}

## ✅ 결정 사항
{decisions_md}

## ⚠️ 미결 사항 및 리스크
{issues_md}

## 📌 할 일
{tasks_md}

---

## 📄 분석 원문
{data.get('detailed_log', '')}
"""


# ==========================================
# 메인 탭 구성
# ==========================================
tab_analyze, tab_kb = st.tabs(["📊 미팅·문서 정밀 분석", "🧠 행사별 전용 AI 지식 학습"])

with tab_analyze:
    c0, c1, c2 = st.columns([0.8, 1.2, 1])
    with c0:
        target_festival = st.selectbox(
            "참고할 행사 지식 선택",
            ["자동 감지"] + FESTIVALS,
            help="행사를 미리 고르면 해당 행사의 누적 지식을 AI가 읽고 분석합니다."
        )
        if target_festival != "자동 감지":
            has_kb = bool(load_knowledge(target_festival))
            st.caption("✅ 학습된 지식 적용됨" if has_kb else "ℹ️ 아직 학습된 지식 없음")
    with c1:
        uploaded_files = st.file_uploader(
            "미팅 음성 또는 PDF 업로드 (여러 파일 동시 선택 가능)",
            type=["mp3", "m4a", "wav", "ogg", "pdf", "txt"],
            accept_multiple_files=True,
        )
    with c2:
        extra_memo = st.text_input("추가 지시사항 (선택)", placeholder="예: 예산 변동 내역과 내가 챙겨야 할 일정 위주로")

    if st.button("⚡ AI 고속 분석 시작", type="primary", disabled=not (uploaded_files and gemini_key)):
        status_box = st.empty()
        t0 = time.time()
        try:
            res_data = analyze_files_fast(gemini_key, is_fast, target_festival, uploaded_files, extra_memo, status_box)
            st.session_state["result"] = res_data
            st.session_state["tasks_table"] = [
                {
                    "전송": True,
                    "담당자": t.get("assignee", "미지정"),
                    "할 일": t.get("content", ""),
                    "마감일": t.get("due_date", ""),
                }
                for t in res_data.get("tasks", [])
            ]
            elapsed = round(time.time() - t0, 1)
            status_box.success(f"분석 완료! ({elapsed}초 소요 · 적용 모델: `{res_data.get('_used_model', '')}`)")
        except Exception as e:
            status_box.error(f"분석 오류: {e}")

    if "result" in st.session_state:
        res = st.session_state["result"]
        st.divider()
        st.subheader("🔎 분류 및 내용 검수")

        if res.get("detailed_log"):
            with st.expander("📄 분석 원문 펼쳐보기"):
                st.markdown(res["detailed_log"])

        r1, r2, r3 = st.columns([1, 1, 2])
        with r1:
            f_idx = FESTIVALS.index(res["festival"]) if res.get("festival") in FESTIVALS else len(FESTIVALS) - 1
            res["festival"] = st.selectbox("축제 카테고리 (폴더)", FESTIVALS, index=f_idx)
        with r2:
            w_idx = WORK_CATEGORIES.index(res["work_category"]) if res.get("work_category") in WORK_CATEGORIES else len(WORK_CATEGORIES) - 1
            res["work_category"] = st.selectbox("업무 카테고리 (컬럼)", WORK_CATEGORIES, index=w_idx)
        with r3:
            res["title"] = st.text_input("회의/문서 제목", value=res.get("title", ""))

        res["summary"] = st.text_area("📝 안건별 상세 요약", value=res.get("summary", ""), height=170)

        col_d, col_i = st.columns(2)
        with col_d:
            decisions_text = st.text_area("✅ 결정 사항", value="\n".join(res.get("decisions", [])), height=105)
            res["decisions"] = [line.strip() for line in decisions_text.splitlines() if line.strip()]
        with col_i:
            issues_text = st.text_area("⚠️ 미결 사항 / 리스크", value="\n".join(res.get("open_issues", [])), height=105)
            res["open_issues"] = [line.strip() for line in issues_text.splitlines() if line.strip()]

        kb_updates_text = st.text_area(
            "🧠 행사 지식에 누적 반영할 신규·변경 사항 (필요 시 수정)",
            value="\n".join(res.get("knowledge_updates", [])),
            height=80,
        )
        if kb_updates_text.strip():
            if st.button(f"🧠 위 변경사항을 '{res['festival']}' 전용 AI 지식에 누적 학습하기"):
                with st.spinner("기존 행사 지식과 병합 중..."):
                    try:
                        existing = load_knowledge(res["festival"])
                        merged, _ = merge_knowledge(
                            gemini_key,
                            is_fast,
                            res["festival"],
                            existing,
                            [],
                            f"[미팅 제목: {res['title']} / 날짜: {res['date']}]\n{kb_updates_text}",
                        )
                        save_knowledge(res["festival"], merged)
                        st.session_state[f"kb_editor_{res['festival']}"] = merged
                        st.success(f"'{res['festival']}' 전용 AI 지식에 누적 학습되었습니다!")
                    except Exception as e:
                        st.error(f"지식 병합 오류: {e}")

        st.markdown("**📌 할 일 목록 (표에서 직접 수정 · 맨 아래 `+` 행 추가 · 행 삭제 가능)**")
        edited_tasks = st.data_editor(
            st.session_state.get("tasks_table", []),
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "전송": st.column_config.CheckboxColumn("전송", default=True, width="small"),
                "담당자": st.column_config.TextColumn("담당자", default="미지정", width="small"),
                "할 일": st.column_config.TextColumn("할 일", width="large"),
                "마감일": st.column_config.TextColumn("마감일 (YYYY-MM-DD)", default="", width="small"),
            },
            key="tasks_editor",
        )

        selected_tasks = [
            {
                "assignee": (row.get("담당자") or "미지정").strip(),
                "content": (row.get("할 일") or "").strip(),
                "due_date": (row.get("마감일") or "").strip(),
            }
            for row in edited_tasks
            if row.get("전송") and (row.get("할 일") or "").strip()
        ]

        st.divider()
        b1, b2, b3 = st.columns(3)

        with b1:
            if st.button("📤 공용 구글 시트로 전송", type="primary", use_container_width=True):
                if not webhook_url:
                    st.warning("사이드바에 Apps Script 웹 앱 URL을 입력하세요.")
                else:
                    full_summary = res["summary"]
                    if res.get("open_issues"):
                        full_summary += "\n\n[미결/리스크]\n" + "\n".join([f"- {i}" for i in res["open_issues"]])
                    payload = {
                        "secret": webhook_secret,
                        "festival": res["festival"],
                        "work_category": res["work_category"],
                        "title": res["title"],
                        "date": res["date"],
                        "summary": full_summary,
                        "decisions": res["decisions"],
                        "tasks": selected_tasks,
                        "author": author_name,
                    }
                    try:
                        resp = requests.post(webhook_url, json=payload, timeout=20)
                        data = resp.json()
                        if data.get("status") == "success":
                            st.success(f"저장 완료! [{data['sheetName']} 바로 열기]({data['url']})")
                        else:
                            st.error(f"시트 오류: {data.get('message')}")
                    except Exception as e:
                        st.error(f"전송 실패: {e}")

        with b2:
            md_text = build_obsidian_md(res, selected_tasks)
            safe_title = re.sub(r'[\\/*?:"<>|]', "", res["title"]).strip()
            st.download_button(
                "📝 옵시디언(.md) 다운로드",
                data=md_text,
                file_name=f"{res['date']}_{safe_title}.md",
                mime="text/markdown",
                use_container_width=True,
            )

        with b3:
            if st.button("✅ 내 Todoist에도 등록", use_container_width=True, disabled=not todoist_token):
                headers = {"Authorization": f"Bearer {todoist_token}", "Content-Type": "application/json"}
                try:
                    for t in selected_tasks:
                        p = {"content": f"[{res['festival']}] {t['content']}"}
                        if t.get("due_date"):
                            p["due_date"] = t["due_date"]
                        r = requests.post("https://api.todoist.com/rest/v2/tasks", headers=headers, json=p, timeout=15)
                        r.raise_for_status()
                    st.success(f"Todoist에 {len(selected_tasks)}건 등록 완료!")
                except Exception as e:
                    st.error(f"Todoist 오류: {e}")

with tab_kb:
    st.subheader("🧠 행사별 마스터 지식 학습·업데이트")
    st.caption("PDF는 PC에서 즉시 텍스트를 추출해 3~5배 빠르게 학습하며, 완료 즉시 오른쪽 화면에 반영됩니다.")

    kb_festival = st.selectbox("학습할 행사 선택", FESTIVALS, key="kb_fest_select")
    current_kb = load_knowledge(kb_festival)

    col_up, col_view = st.columns([1, 1.3])
    with col_up:
        st.markdown("**📥 새 자료 추가 학습**")
        kb_files = st.file_uploader(
            "기획안 PDF, 결과보고서, 음성 등 업로드",
            type=["pdf", "txt", "mp3", "m4a", "wav"],
            accept_multiple_files=True,
            key="kb_uploader",
        )
        kb_memo = st.text_area(
            "또는 텍스트로 변경·확정 사항 직접 입력",
            placeholder="예: 2027 부산밀페스티벌 일정 5월 8~9일 확정, 메인 F&B 라인업에 딘타이펑·이치란 컨택 중...",
            height=130,
        )
        if st.button("🧠 AI로 마스터 지식 자동 병합", type="primary", disabled=not (gemini_key and (kb_files or kb_memo.strip()))):
            t0 = time.time()
            with st.spinner(f"'{kb_festival}' 지식 초고속 병합 중..."):
                try:
                    merged, used_m = merge_knowledge(gemini_key, is_fast, kb_festival, current_kb, kb_files or [], kb_memo)
                    save_knowledge(kb_festival, merged)
                    st.session_state[f"kb_editor_{kb_festival}"] = merged
                    elapsed = round(time.time() - t0, 1)
                    st.success(f"학습 완료! ({elapsed}초 소요 · 모델: `{used_m}`)")
                    st.rerun()
                except Exception as e:
                    st.error(f"학습 오류: {e}")

    with col_view:
        st.markdown(f"**📘 현재 학습된 `{kb_festival}` 마스터 지식**")
        edited_kb = st.text_area(
            "직접 수정 후 저장도 가능합니다",
            value=current_kb,
            height=420,
            key=f"kb_editor_{kb_festival}",
            label_visibility="collapsed",
        )
        if st.button("💾 수동 수정 내용 저장"):
            save_knowledge(kb_festival, edited_kb)
            st.success("저장되었습니다!")

