# Bootstrap: VTool senza Python installato

Avvia VTool da una copia del repo (o dallo ZIP di release) senza
installare Python nel sistema. Tutto finisce in una cartella
temporanea, rimossa a fine esecuzione salvo `--keep-temp`.

```bat
bootstrap\bootstrap.bat --yes            :: web UI su http://127.0.0.1:8765
bootstrap\bootstrap.bat --yes -- --version
bootstrap\bootstrap.bat                  :: chiede conferma prima dei download
```

```powershell
.\bootstrap\bootstrap.ps1 --yes -- search "lofi" --explain-query
```

```bash
./bootstrap/bootstrap.sh --yes           # web UI
./bootstrap/bootstrap.sh --yes -- --version
```

## Come funziona

| Situazione | Cosa succede |
|---|---|
| Python ≥ 3.11 presente (`py` launcher o PATH) | venv temporaneo + `pip install -r requirements.txt` |
| Windows senza Python | scarica il pacchetto **embeddable ufficiale** da python.org (zip: niente installazione, registro o PATH) + `get-pip.py` da PyPA; la cartella temporanea è l'ambiente isolato (l'embeddable non ha il modulo `venv`) |
| Linux/macOS senza Python | CPython non pubblica un embeddable ufficiale: lo script si ferma e stampa i comandi per installare Python, oppure accetta un tuo tarball con `bin/python3` via `--python-url` + `--python-sha256` |

## Sicurezza dei download

- **Nessun download silenzioso**: lo script mostra il piano (URL,
  checksum, cartella temporanea) e chiede conferma. `--yes` la salta,
  per CI e script.
- L'embeddable Windows è pinnato (Python 3.12.9 amd64,
  `https://www.python.org/ftp/python/3.12.9/python-3.12.9-embed-amd64.zip`)
  e verificato con l'MD5 pubblicato da python.org sulla pagina della
  release (`f34996cc1f44c98729ef6ce92d05e41c`); python.org non pubblica
  uno SHA256 per questo file, ma puoi fornirlo tu con
  `--python-sha256 <hex>` e sostituirà l'MD5.
- URL personalizzati (`--python-url`, env
  `VTOOL_BOOTSTRAP_PYTHON_URL`) **richiedono** il checksum
  (`--python-sha256`/`--python-md5`, env
  `VTOOL_BOOTSTRAP_PYTHON_SHA256`/`_MD5`), altrimenti lo script si
  rifiuta di scaricare. `get-pip.py` viene da
  `https://bootstrap.pypa.io/get-pip.py` (PyPA), configurabile con
  `--get-pip-url` e verificabile con `--get-pip-sha256`.
- Le dipendenze Python arrivano da PyPI via pip, come da
  `requirements.txt`.

## Opzioni

- `--yes` — salta la conferma dei download.
- `--keep-temp` — conserva la cartella temporanea (debug/riuso manuale).
- `--temp-dir DIR` — usa `DIR` invece di una cartella temporanea;
  non viene mai cancellata automaticamente.
- `-- <args...>` — argomenti passati a `python -m vtool`
  (senza argomenti: `web`).
- Env `VTOOL_ROOT` — root del repo se lo script è stato spostato.
