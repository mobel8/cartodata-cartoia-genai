# CartoIA - pipeline complet idempotent : deps -> DB -> skills -> geocode -> index RAG -> tests.
# Usage : powershell -ExecutionPolicy Bypass -File scripts/build_all.ps1
# NB : l'ordre est contraignant -- l'index RAG est reconstruit APRES build_db
#      (DELETE+INSERT change les offer_ids), et skills/geocode lisent la table offers.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    throw "venv introuvable : $py -- creer d'abord le venv : python -m venv .venv"
}
Set-Location $root

Write-Host "[1/6] Dependances (pip install -r requirements.txt + -e .)..."
& $py -m pip install -q -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip install requirements.txt en echec" }
& $py -m pip install -q -e .
if ($LASTEXITCODE -ne 0) { throw "pip install -e . en echec" }
Write-Host "      (optionnel, non installe ici : requirements-embeddings.txt pour la couche dense du RAG)"

Write-Host "[2/6] Consolidation SQLite (ingest.build_db : 4 sources -> data/cartoia.db)..."
& $py -m cartoia.ingest.build_db
if ($LASTEXITCODE -ne 0) { throw "build_db en echec (sources JSON presentes ? cf. src/cartoia/config.py)" }

Write-Host "[3/6] Extraction skills lexicon (enrich.skills_lexicon : evidence span exact)..."
& $py -m cartoia.enrich.skills_lexicon
if ($LASTEXITCODE -ne 0) { throw "skills_lexicon en echec" }

Write-Host "[4/6] Geocodage BAN (enrich.geocode : cache data/reference/communes_geo.json)..."
& $py -m cartoia.enrich.geocode
if ($LASTEXITCODE -ne 0) { throw "geocode en echec" }

Write-Host "[5/6] Index RAG (rag.index : BM25 + dense si sentence-transformers ; dense = ~11 min CPU)..."
& $py -m cartoia.rag.index
if ($LASTEXITCODE -ne 0) { throw "rag.index en echec" }

Write-Host "[6/6] Tests pytest..."
& $py -m pytest tests/ -q
if ($LASTEXITCODE -ne 0) { throw "tests en echec" }

Write-Host ""
Write-Host "Build complet OK. Lancer ensuite :"
Write-Host "  .venv\Scripts\streamlit.exe run app/ui.py        (UI)"
Write-Host "  .venv\Scripts\uvicorn.exe app.api:app            (API)"
