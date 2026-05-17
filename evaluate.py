"""
評估腳本 - 驗證 RAG 系統的正確性
符合期末報告評分標準：驗證分析（與 NotebookLM 等前沿工具比較）

執行方式：
  python evaluate.py --mode faithfulness   # 忠實度測試
  python evaluate.py --mode comparison     # 與 baseline LLM 比較
  python evaluate.py --mode all            # 全部評估
"""

import json
import os
import sys
from pathlib import Path

from groq import Groq

sys.path.insert(0, str(Path(__file__).parent / "src"))

from rag_pipeline import generate_answer, load_index, retrieve

VECTOR_STORE = "./vector_store"

TEST_QUESTIONS = [
    {
        "id": "Q1",
        "question": "出發班機延誤超過幾小時才可以申請理賠？",
        "category": "班機延誤",
        "expected_keywords": ["延誤", "小時", "理賠", "申請"],
    },
    {
        "id": "Q2",
        "question": "海外突發疾病住院，醫療費用的理賠上限是多少？",
        "category": "醫療費用",
        "expected_keywords": ["住院", "醫療", "理賠", "金額"],
    },
    {
        "id": "Q3",
        "question": "什麼情況下屬於除外責任，保險公司不予理賠？",
        "category": "除外責任",
        "expected_keywords": ["除外", "不予", "責任"],
    },
    {
        "id": "Q4",
        "question": "旅遊期間行李遺失，如何申請理賠？需要哪些文件？",
        "category": "行李遺失",
        "expected_keywords": ["行李", "遺失", "文件", "申請"],
    },
    {
        "id": "Q5",
        "question": "回程班機延誤和出發班機延誤的理賠條件有什麼不同？",
        "category": "班機延誤（語意歧義）",
        "expected_keywords": ["回程", "出發", "延誤", "差異"],
    },
]


def _get_groq_client():
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise ValueError("請設定 GROQ_API_KEY 環境變數（可至 https://console.groq.com 免費取得）")
    return Groq(api_key=key)


def load_embed_model():
    from sentence_transformers import SentenceTransformer
    config_path = f"{VECTOR_STORE}/config.json"
    model_name = "paraphrase-multilingual-MiniLM-L12-v2"
    if Path(config_path).exists():
        with open(config_path) as f:
            cfg = json.load(f)
        model_name = cfg.get("embed_model", model_name)
    return SentenceTransformer(model_name)


def evaluate_faithfulness(question: str, answer: str, context_chunks: list[dict]) -> dict:
    """使用 Groq Llama3 作為評審，判斷回答是否忠實於 context"""
    client = _get_groq_client()
    context = "\n\n".join([c["text"] for c in context_chunks])
    prompt = f"""你是 RAG 系統的評審。請判斷以下「AI 回答」是否完全基於「參考條文」，不含幻覺。

【用戶問題】
{question}

【參考條文（RAG 檢索到的內容）】
{context[:2000]}

【AI 回答】
{answer}

請輸出 JSON，格式如下（只輸出 JSON，不要其他文字）：
{{
  "faithful": true or false,
  "score": 0.0 到 1.0（1.0 = 完全基於條文，0.0 = 完全幻覺）,
  "reason": "簡短說明"
}}"""

    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = resp.choices[0].message.content.strip()
    # 移除可能的 markdown code block
    raw = raw.replace("```json", "").replace("```", "").strip()
    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        result = {"faithful": False, "score": 0.0, "reason": "無法解析評審回答"}
    return result


def count_citations(answer: str) -> int:
    import re
    return len(re.findall(r"（參考資料\s*\d+", answer))


def baseline_answer(question: str) -> str:
    """不使用 RAG，直接問 Groq LLM（模擬 baseline，無合約知識）"""
    client = _get_groq_client()
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=512,
        messages=[
            {"role": "system", "content": "你是一位旅平險保險專員，根據你的通用知識回答問題，不依賴任何特定合約文件。"},
            {"role": "user", "content": question},
        ],
    )
    return resp.choices[0].message.content


def run_evaluation(mode: str = "all"):
    if not Path(f"{VECTOR_STORE}/insurance.index").exists():
        print("找不到向量索引，請先執行：python agent.py --build --pdf data/contract.pdf")
        return

    index, chunks = load_index(VECTOR_STORE)
    embed_model = load_embed_model()
    results = []

    print(f"\n{'='*60}")
    print(f"RAG 系統評估報告（LLM：Groq Llama 3.3 70B）")
    print(f"{'='*60}\n")

    for tq in TEST_QUESTIONS:
        print(f"[{tq['id']}] {tq['category']}")
        print(f"     Q: {tq['question']}")

        retrieved = retrieve(tq["question"], index, chunks, embed_model, top_k=5)
        rag_result = generate_answer(tq["question"], retrieved)
        rag_ans = rag_result["answer"]

        entry = {
            "id": tq["id"],
            "question": tq["question"],
            "category": tq["category"],
            "rag_answer": rag_ans,
            "top_chunk_score": retrieved[0]["score"] if retrieved else 0,
            "citation_count": count_citations(rag_ans),
        }

        if mode in ("faithfulness", "all"):
            faith = evaluate_faithfulness(tq["question"], rag_ans, retrieved)
            entry["faithfulness_score"] = faith["score"]
            entry["faithfulness_reason"] = faith["reason"]
            print(f"     忠實度分數：{faith['score']:.2f} | {faith['reason']}")

        if mode in ("comparison", "all"):
            baseline_ans = baseline_answer(tq["question"])
            baseline_faith = evaluate_faithfulness(tq["question"], baseline_ans, retrieved)
            entry["baseline_answer"] = baseline_ans
            entry["baseline_faithfulness"] = baseline_faith["score"]

            diff = entry.get("faithfulness_score", 0) - baseline_faith["score"]
            entry["improvement"] = diff
            print(f"     RAG 忠實度：{entry.get('faithfulness_score', 'N/A')} vs Baseline：{baseline_faith['score']:.2f} | 改善：{diff:+.2f}")

        print(f"     Citation 數：{entry['citation_count']} | 最高相似度：{entry['top_chunk_score']:.3f}\n")
        results.append(entry)

    print(f"\n{'='*60}")
    print("整體統計")
    print(f"{'='*60}")

    if any("faithfulness_score" in r for r in results):
        avg_faith = sum(r.get("faithfulness_score", 0) for r in results) / len(results)
        print(f"平均 RAG 忠實度分數：{avg_faith:.2f}")

    if any("baseline_faithfulness" in r for r in results):
        avg_base = sum(r.get("baseline_faithfulness", 0) for r in results) / len(results)
        avg_imp = sum(r.get("improvement", 0) for r in results) / len(results)
        print(f"平均 Baseline 忠實度：{avg_base:.2f}")
        print(f"平均改善幅度：{avg_imp:+.2f}")

    avg_cite = sum(r["citation_count"] for r in results) / len(results)
    print(f"平均 Citation 數：{avg_cite:.1f}")

    output_path = "./evaluation_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n評估結果已儲存至 {output_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="RAG 系統評估")
    parser.add_argument("--mode", choices=["faithfulness", "comparison", "all"], default="all")
    args = parser.parse_args()
    run_evaluation(args.mode)
