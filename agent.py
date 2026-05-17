"""
旅平險 AI 專員 - 互動式問答介面
使用方法：
  python agent.py --build --pdf data/contract.pdf          # 建立索引
  python agent.py                                           # 預設模型問答
  python agent.py --model gpt-4o                           # 指定 OpenAI
  python agent.py --list-models                            # 查看所有可用模型
  python agent.py --query "班機延誤幾小時才賠？"           # 單次問答
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from rag_pipeline import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL,
    build_index_from_pdfs,
    generate_answer,
    list_models,
    load_index,
    retrieve,
)

VECTOR_STORE = "./vector_store"
HISTORY_FILE = "./chat_history.jsonl"

BANNER = """
╔══════════════════════════════════════════════════════╗
║       🛡️  旅平險 AI 專員  Travel Insurance Bot       ║
║   基於 RAG（檢索增強生成）技術，引用合約條文回答    ║
╚══════════════════════════════════════════════════════╝
輸入 'exit' 離開 | 輸入 'history' 查看對話紀錄
輸入 'model <名稱>' 切換 LLM，例如：model gpt-4o
"""


def load_embed_model(save_dir: str = VECTOR_STORE):
    from sentence_transformers import SentenceTransformer

    config_path = f"{save_dir}/config.json"
    model_name = "paraphrase-multilingual-MiniLM-L12-v2"
    if Path(config_path).exists():
        with open(config_path) as f:
            cfg = json.load(f)
        model_name = cfg.get("embed_model", model_name)

    print(f"⏳ 載入 Embedding 模型：{model_name}")
    return SentenceTransformer(model_name)


def save_to_history(entry: dict):
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def show_history():
    if not Path(HISTORY_FILE).exists():
        print("尚無對話紀錄。")
        return
    with open(HISTORY_FILE, encoding="utf-8") as f:
        lines = f.readlines()
    print(f"\n📋 共 {len(lines)} 筆對話紀錄（顯示最近 5 筆）：\n")
    for i, line in enumerate(lines[-5:], 1):
        entry = json.loads(line)
        print(f"[{i}] [{entry.get('model', '?')}] Q: {entry['query']}")
        print(f"     A: {entry['answer'][:120]}...\n")


def run_query(query: str, index, chunks, embed_model, model: str, top_k: int = 5) -> dict:
    print("\n🔍 正在檢索相關條文...")
    retrieved = retrieve(query, index, chunks, embed_model, top_k=top_k)
    print(f"📄 找到 {len(retrieved)} 個相關段落，最高相似度：{retrieved[0]['score']:.3f}")
    print(f"💭 [{model}] 思考中...\n")
    result = generate_answer(query, retrieved, model=model)
    return result


def interactive_mode(index, chunks, embed_model, initial_model: str):
    print(BANNER)
    current_model = initial_model
    info = AVAILABLE_MODELS[current_model]
    print(f"🤖 目前模型：{current_model}（{info['desc']}）\n")

    while True:
        try:
            query = input("❓ 您的問題：").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n感謝使用旅平險 AI 專員，再見！👋")
            break

        if not query:
            continue
        if query.lower() == "exit":
            print("感謝使用旅平險 AI 專員，再見！👋")
            break
        if query.lower() == "history":
            show_history()
            continue
        if query.lower().startswith("model "):
            new_model = query.split(" ", 1)[1].strip()
            if new_model in AVAILABLE_MODELS:
                current_model = new_model
                print(f"✅ 已切換至：{current_model}（{AVAILABLE_MODELS[current_model]['desc']}）\n")
            else:
                print(f"❌ 未知模型：{new_model}")
                list_models()
            continue
        if query.lower() in ("models", "list models", "列出模型"):
            list_models()
            continue

        result = run_query(query, index, chunks, embed_model, current_model)

        print("=" * 60)
        print(f"🤖 [{result['model']}] 回答：\n\n{result['answer']}")
        print("=" * 60)
        print(f"📊 Token：輸入 {result['input_tokens']} | 輸出 {result['output_tokens']}\n")

        save_to_history({
            "query": result["query"],
            "answer": result["answer"],
            "model": result["model"],
            "provider": result["provider"],
            "sources": [
                {"page": c["page"], "source": c["source"], "score": round(c["score"], 4)}
                for c in result["retrieved_chunks"]
            ],
        })


def main():
    parser = argparse.ArgumentParser(description="旅平險 AI 專員")
    parser.add_argument("--build", action="store_true", help="建立向量索引")
    parser.add_argument("--pdf", nargs="+", default=[], help="PDF 路徑（可多個）")
    parser.add_argument("--query", type=str, default=None, help="單次問答")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"LLM 模型（預設：{DEFAULT_MODEL}）")
    parser.add_argument("--list-models", action="store_true", help="列出所有可用模型")
    parser.add_argument("--top-k", type=int, default=5, help="檢索 chunk 數量")
    args = parser.parse_args()

    if args.list_models:
        list_models()
        return

    if args.build:
        if not args.pdf:
            print("❌ 請用 --pdf 指定保險合約 PDF")
            sys.exit(1)
        build_index_from_pdfs(args.pdf, save_dir=VECTOR_STORE)
        return

    if args.model not in AVAILABLE_MODELS:
        print(f"❌ 未知模型：{args.model}")
        list_models()
        sys.exit(1)

    if not Path(f"{VECTOR_STORE}/insurance.index").exists():
        print("❌ 找不到向量索引，請先執行：")
        print("   python agent.py --build --pdf data/your_contract.pdf")
        sys.exit(1)

    index, chunks = load_index(VECTOR_STORE)
    embed_model = load_embed_model(VECTOR_STORE)

    if args.query:
        result = run_query(args.query, index, chunks, embed_model, args.model, args.top_k)
        print(f"\n🤖 [{result['model']}] 回答：\n\n{result['answer']}\n")
    else:
        interactive_mode(index, chunks, embed_model, args.model)


if __name__ == "__main__":
    main()
