import json
import os
import re
import time
from typing import Literal, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError

router = APIRouter()

CHAT_EXTRACTION_MODEL = os.environ.get("CHAT_EXTRACTION_MODEL", "gemini-3.5-flash-lite")


class ExtractedOrder(BaseModel):
    customer_name: Optional[str] = Field(None, description="Nama pelanggan jika disebutkan, jika tidak null")
    phone_number: Optional[str] = Field(None, description="Nomor HP/WA pelanggan persis seperti ditulis, jika tidak ada null")
    shoe_item: Optional[str] = Field(None, description="Merek/tipe/jenis sepatu, jika tidak disebutkan null")
    shoe_material: Optional[
        Literal["canvas", "mesh", "leather", "suede", "nubuck", "knit", "synthetic", "mixed"]
    ] = Field(None, description="Material sepatu jika disebutkan eksplisit, jika tidak null")
    primary_catalog_code: Optional[
        Literal["FAST", "DEEP", "EXPRESS", "UNYELLOW", "REPAINT", "REGLUE"]
    ] = Field(None, description="Kode layanan utama LAVE STREAT jika jelas, jika hanya bertanya/ambigu isi null")
    addon_names: list[str] = Field(default_factory=list, description="Daftar layanan tambahan")
    delivery_method: Optional[
        Literal["drop_off", "pickup", "delivery"]
    ] = Field(None, description="drop_off, pickup, atau delivery")
    target_date: Optional[str] = Field(None, description="Tanggal target format YYYY-MM-DD berdasarkan reference_date, jika tidak ada null")
    extra_notes: Optional[str] = Field(None, description="Catatan tambahan khusus kondisi sepatu/permintaan pelanggan, jika tidak ada null")


class ExtractChatRequest(BaseModel):
    chat_text: str = Field(..., min_length=1, description="Isi chat WhatsApp pelanggan")
    reference_date: str = Field(default="2026-12-11", description="Tanggal acuan format YYYY-MM-DD")


class ExtractChatResponse(BaseModel):
    prompt_mode: Literal["few_shot"] = "few_shot"
    model: str
    latency_sec: float
    data: ExtractedOrder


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


def build_few_shot_prompt(chat_text: str, reference_date: str) -> str:
    return f"{BASE_RULES}\n{FEW_SHOT_EXAMPLES}\nSekarang ekstrak chat berikut:\nreference_date: {reference_date}\nChat: \"{chat_text}\""


def _generate_structured_order(prompt: str, max_retries: int = 3) -> tuple[ExtractedOrder, float]:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY belum dikonfigurasi di environment.")

    client = genai.Client(api_key=api_key)
    cfg = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ExtractedOrder,
        http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)),
    )

    for attempt in range(1, max_retries + 1):
        try:
            t0 = time.perf_counter()
            resp = client.models.generate_content(
                model=CHAT_EXTRACTION_MODEL,
                contents=prompt,
                config=cfg,
            )
            latency = round(time.perf_counter() - t0, 3)
            parsed = ExtractedOrder.model_validate(json.loads(resp.text))
            return parsed, latency
        except ClientError as e:
            if e.code == 429 and attempt < max_retries:
                m = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", str(e))
                wait_sec = min((float(m.group(1)) if m else 5.0) + 1.0, 15.0)
                time.sleep(wait_sec)
            elif e.code == 429:
                raise HTTPException(status_code=429, detail="Batas kuota Gemini API tercapai, silakan coba beberapa saat lagi.")
            else:
                raise HTTPException(status_code=502, detail=f"Kesalahan Gemini API: {e}")
        except ServerError as e:
            if attempt < max_retries:
                time.sleep(min(1.5 * attempt, 5.0))
            else:
                raise HTTPException(status_code=503, detail=f"Layanan Gemini sedang sibuk: {e}")

    raise HTTPException(status_code=503, detail="Gagal mengekstrak chat setelah beberapa percobaan.")


@router.post("/extract-chat", response_model=ExtractChatResponse)
def extract_chat_order(payload: ExtractChatRequest) -> ExtractChatResponse:
    prompt = build_few_shot_prompt(payload.chat_text, payload.reference_date)
    extracted, latency = _generate_structured_order(prompt)
    return ExtractChatResponse(
        prompt_mode="few_shot",
        model=CHAT_EXTRACTION_MODEL,
        latency_sec=latency,
        data=extracted,
    )
