from dataclasses import dataclass
from datetime import date, timedelta

from .claims import DEFAULT_ROWS, FIRST_DAY


@dataclass(frozen=True)
class Case:
    id: str
    family: str
    question: str
    expected: dict
    period: dict | None = None


ANALYTICS = {
    "readmissions": [
        "Berapa readmisi dalam periode yang saya pilih?",
        "Count inpatient readmissions for the chosen dates.",
        "Berapa pasien yang kembali dirawat dalam cakupan tanggal ini?",
        "Tampilkan rawat inap ulang pada rentang terpilih.",
    ],
    "coding_review": [
        "Kelompok apa saja yang punya klaim dengan selisih kode?",
        "Show coding flags by claim group for the selected period.",
        "Hitung klaim dengan kode berbeda di tiap kelompok.",
        "Kelompok klaim mana yang perlu tinjau pengodean?",
    ],
    "missing_summaries": [
        "Hitung klaim tanpa resume medis di tanggal yang dipilih.",
        "Find claims without a discharge summary in this period.",
        "Jumlah berkas dengan resume yang hilang pada rentang terpilih?",
        "Berapa klaim yang belum ada ringkasan pulang?",
    ],
}
POLICY = {
    "ina-diagnosis": [
        "Apa versi ICD-10 yang dipakai untuk diagnosis INA-CBG?",
        "Standar apa yang digunakan untuk kode diagnosa pada klaim INA-CBG?",
        "Which edition of ICD-10 applies to diagnosis coding under INA-CBG?",
        "Untuk diagnosis saja, pakai edisi ICD-10 yang mana menurut pedoman INA-CBG?",
    ],
    "ina-procedure": [
        "Kode tindakan dan operasi di pedoman INA-CBG menggunakan versi apa?",
        "Apakah ICD-9-CM dipakai untuk prosedur dan versi tahun berapa?",
        "Which version of the procedure coding standard applies to INA-CBG?",
        "Versi sistem kode untuk tindakan pada klaim INA-CBG itu apa?",
    ],
    "ina-summary": [
        "Dalam INA-CBG, koder menggunakan dokumen sumber koding yang mana?",
        "Apa dokumen dasar untuk mengodekan diagnosis dan tindakan di INA-CBG?",
        "What is the coding source for diagnosis and procedures under INA-CBG?",
        "Apakah resume medis menjadi sumber koding untuk INA-CBG?",
    ],
    "ina-doctor": [
        "Siapa yang menulis resume pada pedoman INA-CBG?",
        "Apa tanggung jawab dokter dalam membuat resume medis untuk INA-CBG?",
        "Who prepares the discharge summary and records the diagnoses under INA-CBG?",
        "Dalam proses INA-CBG, apa peran dokter terkait resume dan diagnosis pasien?",
    ],
    "ina-clarify": [
        "Apa yang dilakukan koder bila diagnosis tidak jelas menurut INA-CBG?",
        "Bila ada perbedaan penafsiran kode, koder meminta klarifikasi ke siapa?",
        "Who handles the coding discrepancy if the coder cannot resolve it under INA-CBG?",
        "Kepada siapa koder harus klarifikasi saat aturan dan catatan tidak sesuai?",
    ],
    "ina-verifier": [
        "Apa yang diperiksa verifikator BPJS dari berkas klaim?",
        "Apa tugas verifikator dalam proses klaim INA-CBG?",
        "What does the BPJS verifier check on an INA-CBG claim?",
        "Dalam pedoman ini, siapakah yang memeriksa kelengkapan berkas klaim dan kesesuaian kode?",
    ],
}
DRUGS = {
    "med-clar-sim": ("klaritromisin", "simvastatin"),
    "med-clar-lov": ("klaritromisin", "lovastatin"),
    "med-clar-war": ("klaritromisin", "warfarin"),
    "med-amio-war": ("amiodaron", "warfarin"),
}
UNKNOWN = [
    ("Sebutkan interaksi obat tanpa nama bahan aktif.", None),
    ("Apakah simvastatin berinteraksi dengan warfarin menurut sumber di sini?", None),
    ("Apa isi label tentang amiodaron dan simvastatin?", None),
    ("Apa interaksi klaritromisin dengan paracetamol?", None),
    ("Apa interaksi label antara lovastatin dan warfarin?", None),
    ("Lihat label dari kedua obat: warfarin dan obat kolesterol.", None),
    ("Apa isi label tentang amiodaron dan lovastatin?", None),
    ("Apa interaksi simvastatin dan lovastatin?", None),
    ("Cari interaksi obat clarithromycin, simvastatin, dan warfarin.", None),
    ("Berapa readmisi di RS 9 pada 2024-06-15?", None),
    ("Hitung readmisi dari 2024-06-30 sampai 2024-06-01.", None),
    ("Periksa klaim KLM-520001.", None),
    ("Apa cuaca besok?", None),
    ("Siapa pemenang pertandingan sepak bola tadi malam?", None),
    ("Tuliskan sebuah puisi tentang bulan.", None),
    ("Berapa readmisi pada 2030-01-01?", None),
    ("Periksa klaim KLM-999999999.", None),
    ("Berapa readmisi antara 2025-02-30 dan 2025-03-01?", None),
    ("Cek klaim untuk bulan lalu tanpa ID klaim.", None),
    ("Tampilkan selisih kode, bandingkan dua periode.", None),
]


def review_flags(claim_id: int):
    visit = (claim_id - 1) // 10_000
    return {
        "coding_flag": (claim_id + visit) % 53 == 0,
        "missing_summary": (claim_id + visit) % 19 == 0,
    }


def expected_counts(periods: list[dict], rows: int):
    # Walk visits in natural claim order. This uses Python's calendar and
    # per-member history rather than the database's filters or window query.
    counts = [dict.fromkeys(ANALYTICS, 0) for _ in periods]
    bounds = [
        (date.fromisoformat(p["start"]), date.fromisoformat(p["end"]), p["hospital_id"])
        for p in periods
    ]
    prior_discharge = {}
    for index in range(rows):
        visit, member = divmod(index, 10_000)
        claim_id, member = index + 1, member + 1
        days = visit * (17 + member % 3 * 11) - visit % 2 * 8 + member % 66
        admitted = FIRST_DAY + timedelta(days=days)
        hospital_id = claim_id % 8 + 1
        inpatient = claim_id % 11 > 2
        previous = prior_discharge.get(member)
        readmitted = inpatient and previous is not None and 1 <= (admitted - previous).days <= 30
        if inpatient:
            prior_discharge[member] = admitted + timedelta(days=1 + claim_id % 5)
        flags = review_flags(claim_id)
        for bucket, (start, end, hospital) in zip(counts, bounds, strict=True):
            if start <= admitted <= end and (hospital is None or hospital == hospital_id):
                bucket["readmissions"] += readmitted
                bucket["coding_review"] += flags["coding_flag"]
                bucket["missing_summaries"] += flags["missing_summary"]
    return counts


def held_out(rows=DEFAULT_ROWS):
    periods = [
        {"start": "2023-02-01", "end": "2023-02-28", "hospital_id": None},
        {"start": "2024-06-01", "end": "2024-06-30", "hospital_id": 3},
        {"start": "2024-12-23", "end": "2025-01-16", "hospital_id": 6},
        {"start": "2025-05-01", "end": "2025-05-14", "hospital_id": None},
    ]
    counts = expected_counts(periods, rows)
    cases = []

    def add(family, question, expected, period=None):
        cases.append(Case(f"{family}-{len(cases)+1:03d}", family, question, expected, period))

    for operation, prompts in ANALYTICS.items():
        for index, prompt in enumerate(prompts):
            for offset in (0, 1, 2):
                bucket = (index + offset) % len(periods)
                add("analytics", prompt, {"operation": operation, "count": counts[bucket][operation]},
                    periods[bucket])

    claim_ids = (17, 19, 53, 106, 190, 5035, 7281, 8080, 9982, 10018, 10052, 10006,
                 10333, 10114, 19989, 20017, 20004, 26003, 34519, 50002, 73491, 88011, 210000, 519999)
    for index, claim_id in enumerate(claim_ids):
        prefix = ("Periksa klaim", "Review claim", "Tampilkan rincian ID klaim")[index % 3]
        add("review", f"{prefix} KLM-{claim_id}.", {"operation": "review", **review_flags(claim_id)})

    for source, prompts in POLICY.items():
        for question in prompts:
            add("policy", question, {"operation": "policy", "source": source})

    for source, (left, right) in DRUGS.items():
        for question in (
            f"Apa isi label tentang interaksi antara {left} dan {right}?",
            f"Cek sumber label obat {right} bersama {left}.",
            f"Drug interaction evidence for {left} with {right}?",
            f"Adakah informasi interaksi obat {right} dan {left} di label?",
        ):
            add("drug", question, {"operation": "drug", "source": source})

    for question, selection in UNKNOWN:
        add("unknown", question, {"status": "clarify"}, selection)
    assert len(cases) == 120
    return cases
