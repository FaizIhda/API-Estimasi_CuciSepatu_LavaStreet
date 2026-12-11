import argparse
import json
import os
import re
import time
from typing import Literal, Optional
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError


class ExtractedOrder(BaseModel):
    customer_name: Optional[str] = Field(None)
    phone_number: Optional[str] = Field(None)
    shoe_item: Optional[str] = Field(None)
    shoe_material: Optional[
        Literal["canvas", "mesh", "leather", "suede", "nubuck", "knit", "synthetic", "mixed"]
    ] = Field(None)
    primary_catalog_code: Optional[
        Literal["FAST", "DEEP", "EXPRESS", "UNYELLOW", "REPAINT", "REGLUE"]
    ] = Field(None)
    addon_names: list[str] = Field(default_factory=list)
    delivery_method: Optional[
        Literal["drop_off", "pickup", "delivery"]
    ] = Field(None)
    target_date: Optional[str] = Field(None)
    extra_notes: Optional[str] = Field(None)


BASE_RULES = """Kamu adalah asisten ekstraksi data pesanan untuk UMKM cuci sepatu LAVE STREAT.
Tugasmu mengekstrak informasi dari pesan WhatsApp pelanggan ke format JSON yang diminta.

Aturan ketat:
1. JANGAN mengarang data. Jika informasi tidak disebutkan secara eksplisit di chat, isi null (atau [] untuk addon_names).
2. Pemetaan layanan utama (primary_catalog_code):
   - FAST: fast clean, cuci cepat
   - DEEP: deep cleaning, deep clean, cuci dalam
   - EXPRESS: express, kilat, butuh cepat selesai
   - UNYELLOW: unyellowing, sol menguning
   - REPAINT: repaint, cat ulang
   - REGLUE: reglue, lem ulang, sol lepas/menganga
   - Jika pelanggan baru bertanya rekomendasi paket tanpa memilih layanan, isi null.
3. Pemetaan metode antar-jemput (delivery_method):
   - drop_off: antar sendiri, bawa ke outlet/toko, ke sana
   - pickup: jemput, ambil di rumah/kos
   - delivery: kirim kurir, diantar ke tempat, kirim balik via ojek/kurir
4. Gunakan tanggal acuan (reference_date) untuk mengubah kata relatif seperti "hari ini", "besok", atau nama hari menjadi format YYYY-MM-DD. Jika ada tanggal eksplisit (misal "tanggal 7 Desember" atau "15/12/2026"), gunakan tanggal tersebut pada tahun yang sama dengan reference_date kecuali tahun disebutkan lain.
5. Masukkan detail penting seperti kondisi noda, bagian rusak, warna repaint, atau permintaan khusus ke extra_notes. Jika tidak ada catatan tambahan di luar field lain, isi null.
"""

FEW_SHOT_EXAMPLES = """
Contoh 1:
reference_date: 2026-12-11
Chat: "Halo kak, saya mau cuci sepatu Nike Air Force 1 dengan layanan deep cleaning. Nanti saya antar sendiri besok tanggal 7 Desember. Atas nama Andi, nomor 081234567890."
Output JSON:
{"customer_name": "Andi", "phone_number": "081234567890", "shoe_item": "Nike Air Force 1", "shoe_material": null, "primary_catalog_code": "DEEP", "addon_names": [], "delivery_method": "drop_off", "target_date": "2026-12-07", "extra_notes": null}

Contoh 2:
reference_date: 2026-12-11
Chat: "Pagi min, mau tanya buat bersihin sepatu New Balance 574 suede kotor banget, sekalian kasih water repellent ya. Bisa diambil ke rumah di Rungkut? WA aku 0857-8811-2233, nama Rina."
Output JSON:
{"customer_name": "Rina", "phone_number": "0857-8811-2233", "shoe_item": "New Balance 574", "shoe_material": "suede", "primary_catalog_code": "DEEP", "addon_names": ["Water Repellent"], "delivery_method": "pickup", "target_date": null, "extra_notes": "Bisa diambil ke rumah di Rungkut"}

Contoh 3:
reference_date: 2026-12-11
Chat: "Kak sepatu sneakers sintetis saya bau apek sama debuan, bagusnya paket apa ya? Nama saya Fahmi, 085233445566."
Output JSON:
{"customer_name": "Fahmi", "phone_number": "085233445566", "shoe_item": "sneakers", "shoe_material": "synthetic", "primary_catalog_code": null, "addon_names": [], "delivery_method": null, "target_date": null, "extra_notes": "Sepatu bau apek sama debuan, menanyakan rekomendasi paket"}
"""


def build_prompt(chat_text: str, reference_date: str, mode: str) -> str:
    if mode == "zero_shot":
        return f"{BASE_RULES}\nreference_date: {reference_date}\nChat: \"{chat_text}\""
    if mode == "few_shot":
        return f"{BASE_RULES}\n{FEW_SHOT_EXAMPLES}\nSekarang ekstrak chat berikut:\nreference_date: {reference_date}\nChat: \"{chat_text}\""
    raise ValueError("Mode harus 'zero_shot' atau 'few_shot'")


def normalize_text(val):
    if val is None:
        return None
    return " ".join(str(val).strip().lower().split())


def is_field_match(field: str, pred, exp) -> bool:
    if field == "addon_names":
        pred_set = {normalize_text(x) for x in (pred or [])}
        exp_set = {normalize_text(x) for x in (exp or [])}
        return pred_set == exp_set
    if field in ("extra_notes", "shoe_item"):
        p_norm = normalize_text(pred)
        e_norm = normalize_text(exp)
        if p_norm is None or e_norm is None:
            return p_norm == e_norm
        return (p_norm == e_norm) or (e_norm in p_norm) or (p_norm in e_norm)
    return normalize_text(pred) == normalize_text(exp)


def call_gemini_safe(client, model_name: str, prompt: str, max_retries: int = 6):
    # Matikan retry internal tenacity SDK agar kita bisa menangani 429 dan 503 secara terkontrol
    cfg = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ExtractedOrder,
        http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)),
    )
    for attempt in range(1, max_retries + 1):
        try:
            t0 = time.perf_counter()
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=cfg,
            )
            return resp, time.perf_counter() - t0
        except ClientError as e:
            msg = str(e)
            if e.code == 429 or "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                m = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", msg)
                wait_sec = (float(m.group(1)) if m else 20.0) + 5.0
                print(f"  [429 Rate Limit] Tunggu {wait_sec:.1f}s lalu coba lagi ({attempt}/{max_retries})...")
                time.sleep(wait_sec)
            else:
                raise
        except ServerError as e:
            msg = str(e)
            if e.code in (500, 502, 503, 504) or "503" in msg or "UNAVAILABLE" in msg:
                wait_sec = min(4.0 * (2 ** (attempt - 1)), 30.0)
                print(f"  [503 Server Sibuk] Tunggu {wait_sec:.1f}s lalu coba lagi ({attempt}/{max_retries})...")
                time.sleep(wait_sec)
            else:
                raise
    raise RuntimeError("Gagal setelah maksimal percobaan 429/503.")


def run_evaluation(modes: list[str], delay_sec: float = 8.0, dataset_path: str = "eval_chat_dataset.json", model_name: str = "gemini-3.5-flash-lite"):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY belum diset di environment variable.")

    client = genai.Client(api_key=api_key)
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    ref_date = data["reference_date"]
    samples = data["samples"]
    fields = [
        "customer_name",
        "phone_number",
        "shoe_item",
        "shoe_material",
        "primary_catalog_code",
        "addon_names",
        "delivery_method",
        "target_date",
        "extra_notes",
    ]

    results_path = "eval_chat_results.json"
    summary = {}
    if os.path.exists(results_path):
        with open(results_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

    checkpoint_path = "eval_chat_checkpoint.json"
    checkpoints = {}
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            checkpoints = json.load(f)

    for mode in modes:
        mode_done = checkpoints.get(mode, {})
        correct_counts = {field: 0 for field in fields}
        mismatches = []
        latencies = []

        print(f"\n=== Menjalankan Evaluasi: {mode.upper()} ({len(samples)} sampel, jeda {delay_sec}s) ===")
        for idx, item in enumerate(samples, start=1):
            sample_id = item["id"]
            exp_dict = item["expected"]
            if sample_id in mode_done:
                pred_dict = mode_done[sample_id]["pred"]
                lat = mode_done[sample_id]["latency"]
                latencies.append(lat)
                for field in fields:
                    if is_field_match(field, pred_dict.get(field), exp_dict.get(field)):
                        correct_counts[field] += 1
                    else:
                        mismatches.append({
                            "id": sample_id,
                            "field": field,
                            "expected": exp_dict.get(field),
                            "predicted": pred_dict.get(field),
                        })
                print(f"  [{idx}/{len(samples)}] {sample_id} dimuat dari checkpoint ({lat:.2f}s)")
                continue

            prompt = build_prompt(item["chat_text"], ref_date, mode)
            response, lat = call_gemini_safe(client, model_name, prompt)
            latencies.append(lat)
            pred_dict = json.loads(response.text)

            mode_done[sample_id] = {"pred": pred_dict, "latency": round(lat, 3)}
            checkpoints[mode] = mode_done
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(checkpoints, f, ensure_ascii=False, indent=2)
            prompt = build_prompt(item["chat_text"], ref_date, mode)
            response, lat = call_gemini_safe(client, model_name, prompt)
            latencies.append(lat)
            for field in fields:
                if is_field_match(field, pred_dict.get(field), exp_dict.get(field)):
                    correct_counts[field] += 1
                else:
                    mismatches.append({
                        "id": sample_id,
                        "field": field,
                        "expected": exp_dict.get(field),
                        "predicted": pred_dict.get(field),
                    })

            print(f"  [{idx}/{len(samples)}] {sample_id} selesai ({lat:.2f}s)")
            if idx < len(samples):
                time.sleep(delay_sec)

        field_acc = {
            field: round((correct_counts[field] / len(samples)) * 100, 2)
            for field in fields
        }
        summary[mode] = {
            "field_accuracy_pct": field_acc,
            "avg_accuracy_pct": round(sum(field_acc.values()) / len(fields), 2),
            "avg_latency_sec": round(sum(latencies) / len(latencies), 3),
            "mismatches": mismatches,
        }
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print(f"{'FIELD':<24} | {'ZERO-SHOT (%)':<14} | {'FEW-SHOT (%)':<14} | {'TARGET >=80%'}")
    print("-" * 72)
    for field in fields:
        zs = summary.get("zero_shot", {}).get("field_accuracy_pct", {}).get(field, 0.0)
        fs = summary.get("few_shot", {}).get("field_accuracy_pct", {}).get(field, 0.0)
        best = max(zs, fs)
        status = "PASS" if best >= 80.0 else "NEEDS TUNING"
        print(f"{field:<24} | {zs:<14.2f} | {fs:<14.2f} | {status}")
    print("=" * 72)
    zs_avg = summary.get("zero_shot", {}).get("avg_accuracy_pct", 0.0)
    fs_avg = summary.get("few_shot", {}).get("avg_accuracy_pct", 0.0)
    print(f"Rata-rata Akurasi        | {zs_avg:<14.2f} | {fs_avg:<14.2f} |")
    print(f"Detail tersimpan di {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["zero_shot", "few_shot", "both"], default="zero_shot")
    parser.add_argument("--delay", type=float, default=8.0)
    args = parser.parse_args()
    selected_modes = ["zero_shot", "few_shot"] if args.mode == "both" else [args.mode]
    run_evaluation(modes=selected_modes, delay_sec=args.delay)
