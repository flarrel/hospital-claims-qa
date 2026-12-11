type Cell = string | number | boolean | null;
type Row = Record<string, Cell>;
type Source = { id: string; label: string; detail: string; url?: string };
type Period = { start: string; end: string; hospital_id: number | null };
type ResponseData = {
    answer: string;
    status: "answered" | "clarify";
    sources: Source[];
    period: Period | null;
    rows: Row[];
    trace: { total_ms: number };
};
type Dataset = { rows: number; start: string; as_of: string };

const form = document.querySelector<HTMLFormElement>("#question-form")!;
const question = document.querySelector<HTMLTextAreaElement>("#question")!;
const start = document.querySelector<HTMLInputElement>("#start")!;
const end = document.querySelector<HTMLInputElement>("#end")!;
const hospital = document.querySelector<HTMLSelectElement>("#hospital")!;
const button = document.querySelector<HTMLButtonElement>("#submit")!;
const result = document.querySelector<HTMLElement>(".result")!;
const answer = document.querySelector<HTMLParagraphElement>("#result-text")!;
const period = document.querySelector<HTMLParagraphElement>("#result-period")!;
const table = document.querySelector<HTMLDivElement>("#result-table")!;
const links = document.querySelector<HTMLUListElement>("#source-list")!;
const noLinks = document.querySelector<HTMLParagraphElement>("#source-empty")!;
const elapsed = document.querySelector<HTMLSpanElement>("#runtime")!;
const number = new Intl.NumberFormat("id-ID");
const labels: Record<string, string> = {
    claim_id: "ID klaim", hospital_id: "Rumah sakit", admitted: "Tanggal masuk",
    discharged: "Tanggal pulang", prior_claim_id: "Klaim sebelumnya", prior_discharge: "Pulang sebelumnya",
    days: "Jeda (hari)", claim_group: "Kelompok", claims: "Jumlah klaim",
    flagged: "Tanda tinjau", recorded_icd: "ICD di catatan", submitted_icd: "ICD di pengajuan",
    missing_summary: "Resume belum ada", coding_flag: "Kode berbeda",
};

for (let id = 1; id <= 8; id += 1) {
    hospital.add(new Option("RS " + id, String(id)));
}

async function loadDataset(): Promise<void> {
    const response = await fetch("/api/status");
    if (!response.ok) return;
    const dataset: Dataset = await response.json();
    document.querySelector("#dataset-rows")!.textContent = number.format(dataset.rows);
    document.querySelector("#dataset-period")!.textContent = dataset.start + " sampai " + dataset.as_of;
    const cutoff = new Date(dataset.as_of + "T00:00:00Z");
    cutoff.setUTCDate(cutoff.getUTCDate() - 29);
    start.value = cutoff.toISOString().slice(0, 10);
    end.value = dataset.as_of;
    for (const field of [start, end]) {
        field.min = dataset.start;
        field.max = dataset.as_of;
    }
}

function displayCell(key: string, value: Cell): string {
    if (value === null) return "—";
    if (key.endsWith("claim_id")) return "KLM-" + value;
    if (key === "hospital_id") return "RS " + value;
    if (typeof value === "boolean") return value ? "Ya" : "Tidak";
    return typeof value === "number" ? number.format(value) : value;
}

function showRows(rows: Row[]): void {
    if (!rows.length) return;
    const keys = Object.keys(rows[0]);
    const grid = document.createElement("table");
    const header = grid.createTHead().insertRow();
    for (const key of keys) {
        const cell = document.createElement("th");
        cell.scope = "col";
        cell.textContent = labels[key] ?? key;
        header.append(cell);
    }
    const body = grid.createTBody();
    for (const record of rows) {
        const row = body.insertRow();
        for (const key of keys) row.insertCell().textContent = displayCell(key, record[key]);
    }
    table.append(grid);
}

function showSources(sources: Source[]): void {
    noLinks.hidden = sources.length > 0;
    for (const source of sources) {
        const item = document.createElement("li");
        if (source.url && source.url.startsWith("https://")) {
            const link = document.createElement("a");
            link.href = source.url;
            link.rel = "noreferrer";
            link.target = "_blank";
            link.textContent = source.label;
            item.append(link);
        } else {
            item.append(source.label);
        }
        const detail = document.createElement("span");
        detail.textContent = source.detail;
        item.append(detail);
        links.append(item);
    }
}

for (const example of document.querySelectorAll<HTMLButtonElement>("[data-question]")) {
    example.addEventListener("click", () => {
        question.value = example.dataset.question ?? "";
        question.focus();
    });
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const value = question.value.trim();
    if (value.length < 3 || button.disabled) return;
    button.disabled = true;
    result.setAttribute("aria-busy", "true");
    answer.className = "empty";
    answer.textContent = "Sedang menyiapkan jawaban…";
    period.hidden = true;
    elapsed.textContent = "";
    table.replaceChildren();
    links.replaceChildren();
    noLinks.hidden = false;
    try {
        const selection = start.value && end.value ? {
            start: start.value, end: end.value,
            hospital_id: hospital.value ? Number(hospital.value) : null,
        } : null;
        const response = await fetch("/api/questions", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question: value, period: selection }),
        });
        if (!response.ok) {
            const body = await response.json().catch(() => null);
            throw new Error(typeof body?.detail === "string" ? body.detail : "Periksa pertanyaan dan rentang tanggal.");
        }
        const data: ResponseData = await response.json();
        answer.className = data.status === "clarify" ? "subtle" : "";
        answer.textContent = data.answer;
        elapsed.textContent = number.format(Math.round(data.trace.total_ms)) + " ms";
        if (data.period) {
            const house = data.period.hospital_id ? " · RS " + data.period.hospital_id : " · Semua rumah sakit";
            period.textContent = data.period.start + " sampai " + data.period.end + house;
            period.hidden = false;
        }
        showRows(data.rows);
        showSources(data.sources);
    } catch (error) {
        answer.className = "error";
        answer.textContent = error instanceof Error ? error.message : "Permintaan gagal. Coba lagi.";
    } finally {
        button.disabled = false;
        result.setAttribute("aria-busy", "false");
    }
});

loadDataset().catch(() => {
    answer.textContent = "Status layanan belum tersedia. Muat ulang halaman setelah layanan siap.";
});
