import openai
import requests
import json
import sys
import time
import os
import re
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "YOUR_API_KEY")
OLLAMA_MODEL = "llama3.2"
OPENAI_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are a meeting transcription parser.
Extract tasks, decisions, and a summary from meeting text.
Return ONLY valid JSON, no markdown, no extra text."""

EXTRACTION_PROMPT = """Прочитай цей текст зустрічі та витягни:
1. summary (одне речення на українській мові)
2. tasks (список завдань з owner, task, deadline)
3. decisions (рішення, які було прийнято)

Текст:
{text}

Поверни ТІЛЬКИ JSON, нічого більше:
{{
  "summary": "...",
  "tasks": [
    {{"owner": "...", "task": "...", "deadline": "..."}}
  ],
  "decisions": ["..."]
}}"""


def count_tokens_approx(text: str) -> int:
    return int(len(text.split()) * 1.3)


def extract_json_from_text(text: str) -> str:
    """Витягує JSON з тексту, навіть якщо він обгорнутий у markdown."""
    # Спробуй знайти JSON блок
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if match:
        return match.group(1)
    # Знайди перший { ... }
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        return match.group(0)
    return text


def call_ollama(prompt: str) -> tuple[str, float, int, int]:
    """Повертає (response_text, latency_sec, input_tokens, output_tokens)."""
    input_tokens = count_tokens_approx(prompt)

    start = time.time()
    try:
        response = requests.post(
            'http://localhost:11434/api/generate',
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False
            },
            timeout=120
        )
        response.raise_for_status()
    except requests.exceptions.ConnectionError:
        print("❌ Ollama не запущена. Запусти: ollama serve")
        return None, 0, input_tokens, 0
    except Exception as e:
        print(f"❌ Ollama помилка: {e}")
        return None, 0, input_tokens, 0

    latency = time.time() - start
    data = response.json()
    result_text = data.get('response', '')
    output_tokens = count_tokens_approx(result_text)

    return result_text, latency, input_tokens, output_tokens


def call_openai(prompt: str) -> tuple[str, float, int, int]:
    """Повертає (response_text, latency_sec, input_tokens, output_tokens)."""
    client = openai.OpenAI(api_key=OPENAI_API_KEY)
    input_tokens = count_tokens_approx(prompt)

    start = time.time()
    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"}
        )
    except Exception as e:
        print(f"❌ OpenAI помилка: {e}")
        return None, 0, input_tokens, 0

    latency = time.time() - start
    result_text = response.choices[0].message.content

    # Використовуємо точний підрахунок токенів з API відповіді
    if response.usage:
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens
    else:
        output_tokens = count_tokens_approx(result_text)

    return result_text, latency, input_tokens, output_tokens


def extract_meeting_data(text: str, provider: str = "ollama") -> dict:
    """
    Витягує структурований JSON з транскрипту зустрічі.

    Returns:
        dict з ключами: data, json_valid, latency, input_tokens, output_tokens, cost
    """
    prompt = EXTRACTION_PROMPT.format(text=text)

    if provider == "ollama":
        raw, latency, in_tok, out_tok = call_ollama(prompt)
        cost = 0.0
    elif provider == "openai":
        raw, latency, in_tok, out_tok = call_openai(prompt)
        # gpt-4o-mini: $0.15 / 1M input + $0.60 / 1M output
        cost = (in_tok / 1_000_000) * 0.15 + (out_tok / 1_000_000) * 0.60
    else:
        raise ValueError(f"Unknown provider: {provider}")

    if raw is None:
        return {
            "data": None, "json_valid": False,
            "latency": latency, "input_tokens": in_tok,
            "output_tokens": out_tok, "total_tokens": in_tok + out_tok,
            "cost": cost
        }

    cleaned = extract_json_from_text(raw)
    try:
        parsed = json.loads(cleaned)
        json_valid = True
    except json.JSONDecodeError:
        print(f"  ⚠️  Невалідний JSON від {provider}: {cleaned[:150]}...")
        parsed = None
        json_valid = False

    return {
        "data": parsed,
        "json_valid": json_valid,
        "latency": latency,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": in_tok + out_tok,
        "cost": cost
    }


def print_result(result: dict, provider: str, dataset: str):
    status = "✅" if result["json_valid"] else "❌"
    tasks_count = len(result["data"].get("tasks", [])) if result["data"] else 0

    print(f"\n{'='*60}")
    print(f"  {status} {provider.upper()} | {dataset}")
    print(f"{'='*60}")

    if result["data"]:
        print(json.dumps(result["data"], indent=2, ensure_ascii=False))
    else:
        print("  (немає валідного JSON)")

    print(f"\n  📊 Метрики:")
    print(f"     Завдань знайдено : {tasks_count}")
    print(f"     Latency          : {result['latency']:.2f}s")
    print(f"     Токени (in/out)  : {result['input_tokens']} / {result['output_tokens']}")
    print(f"     Всього токенів   : {result['total_tokens']}")
    print(f"     Вартість         : ${result['cost']:.6f}")


def run_evaluation(text: str, dataset_name: str, providers: list[str], results_dir: str):
    eval_rows = []

    for provider in providers:
        print(f"\n🔄 Запускаю {provider} на '{dataset_name}'...")
        result = extract_meeting_data(text, provider=provider)
        print_result(result, provider, dataset_name)

        # Збережи JSON результат
        output_path = f"{results_dir}/{dataset_name}_{provider}.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result["data"] or {}, f, indent=2, ensure_ascii=False)

        tasks_count = len(result["data"].get("tasks", [])) if result["data"] else 0
        eval_rows.append({
            "dataset": dataset_name,
            "provider": provider,
            "json_valid": "✅" if result["json_valid"] else "❌",
            "tasks_found": tasks_count,
            "hallucinations": "?",  # перевіряється вручну
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "total_tokens": result["total_tokens"],
            "cost_usd": f"${result['cost']:.6f}",
            "latency_sec": f"{result['latency']:.2f}s"
        })

    return eval_rows


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    samples_dir = os.path.join(base_dir, "samples")
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    datasets = {
        "simple": os.path.join(samples_dir, "simple_meeting.txt"),
        "chaotic": os.path.join(samples_dir, "chaotic_standup.txt"),
        "technical": os.path.join(samples_dir, "technical_sync.txt"),
    }

    # Якщо передано конкретний файл — тестуємо тільки його
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
        with open(input_file, 'r', encoding='utf-8') as f:
            text = f.read()
        dataset_name = os.path.splitext(os.path.basename(input_file))[0]
        datasets = {dataset_name: input_file}

    providers = ["ollama", "openai"]
    all_eval_rows = []

    for dataset_name, filepath in datasets.items():
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()
        rows = run_evaluation(text, dataset_name, providers, results_dir)
        all_eval_rows.extend(rows)

    # Виведи підсумкову таблицю
    print(f"\n\n{'='*80}")
    print("  ПІДСУМКОВА ТАБЛИЦЯ ОЦІНЮВАННЯ")
    print(f"{'='*80}")
    header = f"{'Dataset':<12} {'Provider':<10} {'JSON':<6} {'Tasks':<7} {'Tokens':<8} {'Cost':<12} {'Latency':<10}"
    print(header)
    print("-" * 80)
    for row in all_eval_rows:
        print(
            f"{row['dataset']:<12} {row['provider']:<10} {row['json_valid']:<6} "
            f"{row['tasks_found']:<7} {row['total_tokens']:<8} {row['cost_usd']:<12} {row['latency_sec']:<10}"
        )

    # Збережи CSV
    csv_path = os.path.join(base_dir, "eval_results.csv")
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write("Dataset,Provider,JSON Valid,Tasks Found,Hallucinations,Input Tokens,Output Tokens,Total Tokens,Cost USD,Latency sec\n")
        for row in all_eval_rows:
            f.write(
                f"{row['dataset']},{row['provider']},{row['json_valid']},"
                f"{row['tasks_found']},{row['hallucinations']},"
                f"{row['input_tokens']},{row['output_tokens']},{row['total_tokens']},"
                f"{row['cost_usd']},{row['latency_sec']}\n"
            )
    print(f"\n✅ Результати збережено: {csv_path}")
