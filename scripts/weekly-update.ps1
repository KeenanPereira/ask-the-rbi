# Loads new RBI notifications into the local database.
#
# Run it by hand, or let Windows run it every Monday at 07:30 (run this once):
#   schtasks /Create /TN "RBI weekly update" /SC WEEKLY /D MON /ST 07:30 /TR "powershell -NoProfile -File <full path>\scripts\weekly-update.ps1"
Set-Location (Split-Path $PSScriptRoot -Parent)
& .\.venv\Scripts\python.exe -X utf8 -m asktherbi update
exit $LASTEXITCODE
