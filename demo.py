"""
Demo 腳本：用合成資料測試 RAG Pipeline（不需要真實保險 PDF）
適合在取得合約前先驗證系統是否正常運作。

使用方式：
  python demo.py                           # 預設用 Claude
  python demo.py --model gpt-4o           # 用 GPT-4o
  python demo.py --list-models            # 列出所有可用模型
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

VECTOR_STORE = "./vector_store_demo"

# 模擬旅平險合約條文（示範用）
SAMPLE_CONTRACT = """
第一條 承保範圍
本保險承保被保險人於保險期間內，因遭受意外事故所致之身故、殘廢、
醫療費用及其他相關損失。

第五條 班機延誤
被保險人搭乘預定航班，因航空公司因素導致班機延誤達四（4）小時以上（含），
且被保險人已完成搭機報到手續者，本公司按每四小時新台幣一千元整給付，
最高給付金額為新台幣八千元整。
回程班機延誤：被保險人返程班機延誤超過六（6）小時，始得申請理賠，
給付標準與出發班機相同。

第七條 海外突發疾病醫療費用
被保險人於旅遊期間，在海外因突發疾病緊急就醫，本公司給付實際醫療費用，
每次事故最高理賠上限為新台幣三十萬元整。
若住院超過三（3）日者，加給每日住院補助新台幣一千五百元，最多三十日。

第十條 行李遺失或損毀
被保險人因旅遊期間行李遭竊、遺失或航空公司托運損毀，
申請理賠須檢附以下文件：
1. 理賠申請書
2. 機票或登機證影本
3. 警察局報案證明（遭竊或遺失）
4. 航空公司出具之財產損失報告（Property Irregularity Report，PIR）
5. 受損物品照片及估價單
每次事故理賠上限為新台幣五萬元，單件物品最高一萬元。

第十五條 除外責任
下列情形本公司不負給付保險金之責任：
1. 被保險人故意行為所致之損失
2. 被保險人從事競技、特技表演等危險活動
3. 戰爭、內亂或核子事故
4. 精神疾病或自殺行為
5. 旅遊目的地為外交部公告之旅遊警示第三級（紅色）以上地區

附表一：各項給付標準一覽表
| 給付項目 | 給付金額（上限） |
|----------|----------------|
| 身故保險金 | 200萬元 |
| 完全殘廢 | 200萬元 |
| 海外急難救助 | 10萬元 |
| 班機延誤（出發） | 8,000元 |
| 班機延誤（回程） | 8,000元 |
| 行李遺失 | 50,000元 |
| 海外醫療費用 | 300,000元 |
"""

DEMO_QUESTIONS = [
    "出發班機延誤幾小時可以申請理賠？金額是多少？",
    "回程班機延誤和出發班機延誤的條件有何不同？",
    "行李遺失要準備哪些文件才能申請理賠？",
    "什麼情況下保險公司不賠？",
]


def build_demo_index():
    from rag_pipeline import chunk_pages, embed_chunks, build_faiss_index, save_index

    pages = [{"page": 1, "text": SAMPLE_CONTRACT, "source": "sample_contract.pdf"}]
    chunks = chunk_pages(pages, chunk_size=300, chunk_overlap=60)
    embeddings, chunks = embed_chunks(chunks)
    index = build_faiss_index(embeddings)
    save_index(index, chunks, save_dir=VECTOR_STORE)

    with open(f"{VECTOR_STORE}/config.json", "w") as f:
        json.dump({"embed_model": "paraphrase-multilingual-MiniLM-L12-v2"}, f)

    print("\n✅ Demo 索引建立完成！\n")
    return index, chunks


def run_demo(model: str):
    from sentence_transformers import SentenceTransformer
    from rag_pipeline import load_index, retrieve, generate_answer, AVAILABLE_MODELS

    print(f"🚀 旅平險 AI 專員 - Demo 模式")
    print(f"   LLM：{model}（{AVAILABLE_MODELS[model]['desc']}）")
    print(f"   資料：合成合約條文（不需真實 PDF）\n")

    if not Path(f"{VECTOR_STORE}/insurance.index").exists():
        index, chunks = build_demo_index()
    else:
        index, chunks = load_index(VECTOR_STORE)

    embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    for q in DEMO_QUESTIONS:
        print(f"❓ {q}")
        retrieved = retrieve(q, index, chunks, embed_model, top_k=3)
        result = generate_answer(q, retrieved, model=model)
        print(f"🤖 {result['answer']}\n")
        print("-" * 50 + "\n")


def main():
    from rag_pipeline import list_models, AVAILABLE_MODELS, DEFAULT_MODEL

    parser = argparse.ArgumentParser(description="旅平險 AI 專員 Demo")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"LLM 模型（預設：{DEFAULT_MODEL}）")
    parser.add_argument("--list-models", action="store_true", help="列出所有可用模型")
    args = parser.parse_args()

    if args.list_models:
        list_models()
        return

    if args.model not in AVAILABLE_MODELS:
        print(f"❌ 未知模型：{args.model}")
        list_models()
        return

    run_demo(args.model)


if __name__ == "__main__":
    main()
