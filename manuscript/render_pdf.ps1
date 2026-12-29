# Render manuscript.docx to manuscript.pdf.
#
# Two engines, tried in order:
#
#   1. WPS Office, through its own command-line converter (clitool/wpscli.exe
#      word2pdf).  Fast -- about two seconds for this document -- and it is the
#      engine that works on this machine.
#   2. Microsoft Word, through COM, as a fallback.
#
# Why the fallback exists at all, and why this script is split into a supervisor
# and a worker:
#
# Word's PDF export can hang forever.  Observed here: every ExportAsFixedFormat
# call stopped returning, even for a blank one-word document, while Word itself
# stayed responsive.  The Application event log showed "Office Subscription
# licensing exception: Error Code: 0x305" at the same time, so the cause was
# Word's own activation and nothing in this repository could work around it.
#
# A hung COM call cannot be interrupted from its own thread, so an earlier
# version of this script -- which called ExportAsFixedFormat directly and relied
# on try/finally -- leaked a process per attempt, each spinning a full CPU core.
# Hence: the export runs in a child process that the parent can kill on a
# deadline, and Word is torn down by PID rather than by Quit(), which is another
# COM call into the same wedged server.
#
# Usage:
#   powershell -File render_pdf.ps1                 # WPS, then Word if it fails
#   powershell -File render_pdf.ps1 -Engine wps     # WPS only
#   powershell -File render_pdf.ps1 -Engine word    # Word only
#
# Logs each step to render_pdf.log.
param(
    [ValidateSet("auto", "wps", "word")]
    [string]$Engine = "auto",
    [switch]$Worker,
    [int]$TimeoutSeconds = 600,
    [int]$WorkerAttempts = 3
)

$ErrorActionPreference = "Stop"
$psScript = Join-Path $PSScriptRoot "render_pdf.ps1"
$source = Join-Path $PSScriptRoot "manuscript.docx"
$target = Join-Path $PSScriptRoot "manuscript.pdf"
$log = Join-Path $PSScriptRoot "render_pdf.log"

#: WPS's install root, read from the registry rather than hardcoded -- it embeds
#: a version number, so a path written into this file would rot on update.
function Get-WpsCli {
    foreach ($key in @("HKLM:\SOFTWARE\kingsoft\Office\6.0\Common",
                       "HKLM:\SOFTWARE\Wow6432Node\kingsoft\Office\6.0\Common",
                       "HKCU:\Software\kingsoft\Office\6.0\Common")) {
        if (-not (Test-Path $key)) { continue }
        $root = (Get-ItemProperty $key -ErrorAction SilentlyContinue).InstallRoot
        if (-not $root) { continue }
        $cli = Join-Path $root "clitool\wpscli.exe"
        if (Test-Path $cli) { return $cli }
    }
    return $null
}

function Note([string]$message) {
    $line = "{0}  {1}" -f (Get-Date -Format "HH:mm:ss"), $message
    Add-Content -Path $log -Value $line
    Write-Output $line
}

# ------------------------------------------------------------ WPS engine
function Invoke-Wps {
    $cli = Get-WpsCli
    if (-not $cli) {
        Note "WPS: wpscli.exe not found; skipping this engine"
        return $false
    }
    Note ("WPS: " + $cli)

    $work = Join-Path $env:TEMP ("wps_" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $work | Out-Null
    $staged = Join-Path $work "manuscript.docx"
    Copy-Item $source $staged -Force
    $rendered = Join-Path $work "out.pdf"

    try {
        # wpscli writes its progress bar to stderr, and with
        # ErrorActionPreference=Stop PowerShell promotes any native-command
        # stderr output to a terminating error -- so a *successful* conversion
        # looked like a throw and the script skipped the result.  The exit code
        # and the output file are the things that decide whether it worked;
        # stderr is just narration.
        $previous = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        $output = & $cli word2pdf $staged -o $rendered 2>&1
        $exitCode = $LASTEXITCODE
        $ErrorActionPreference = $previous
        foreach ($line in $output) { Note ("  | " + $line) }
        Note ("  exit code " + $exitCode)
    } catch {
        Note ("  WPS threw: " + $_.Exception.Message)
        return $false
    }

    if ((Test-Path $rendered) -and ((Get-Item $rendered).Length -gt 10000)) {
        Copy-Item $rendered $target -Force
        Note ("wrote $target (" + (Get-Item $target).Length + " bytes)")
        return $true
    }
    Note "  WPS produced no usable PDF"
    return $false
}

# ----------------------------------------------------------- worker (Word)
# Only the Word path needs the child process, because only the Word path hangs.
if ($Worker) {
    $rendered = Join-Path $env:TEMP ("m_" + [guid]::NewGuid().ToString("N") + ".pdf")
    $wordPid = $null
    $word = $null
    try {
        $before = @(Get-Process WINWORD -ErrorAction SilentlyContinue |
                    Select-Object -ExpandProperty Id)
        $word = New-Object -ComObject Word.Application
        $after = @(Get-Process WINWORD -ErrorAction SilentlyContinue |
                   Select-Object -ExpandProperty Id)
        $wordPid = $after | Where-Object { $_ -notin $before } | Select-Object -First 1

        $word.Visible = $false
        $word.DisplayAlerts = 0
        $document = $word.Documents.Open($source, $false, $true)
        Write-Output ("opened; paragraphs = " + $document.Paragraphs.Count)
        $document.ExportAsFixedFormat($rendered, 17)
        Write-Output "export returned"
        $document.Close($false)
    } finally {
        if ($wordPid) {
            Stop-Process -Id $wordPid -Force -ErrorAction SilentlyContinue
            Write-Output ("killed WINWORD pid " + $wordPid)
        }
        if ($word) {
            [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) |
                Out-Null -ErrorAction SilentlyContinue
        }
    }
    if ((Test-Path $rendered) -and ((Get-Item $rendered).Length -gt 10000)) {
        Write-Output ("RENDERED=" + $rendered)
    }
    exit 0
}

# ------------------------------------------------------------ supervisor
Set-Content -Path $log -Value "render started (engine=$Engine)"
Note "source: $source"

if (-not (Test-Path $source)) {
    Note "no manuscript.docx to render"
    exit 1
}

# clear leftovers from an earlier run: a stale WINWORD holds the document
$stale = Get-Process WINWORD -ErrorAction SilentlyContinue
if ($stale) {
    Note ("clearing " + @($stale).Count + " stale WINWORD process(es)")
    $stale | Stop-Process -Force -ErrorAction SilentlyContinue
}

# ------------------------------------------------------------------ WPS first
if ($Engine -in @("auto", "wps")) {
    if (Invoke-Wps) {
        Note "render finished (WPS)"
        exit 0
    }
    if ($Engine -eq "wps") {
        Note "render failed (WPS only, as requested)"
        exit 1
    }
    Note "falling back to Word"
}

# ----------------------------------------------------------------- then Word
for ($attempt = 1; $attempt -le $WorkerAttempts; $attempt++) {
    Note "word attempt $attempt of $WorkerAttempts (limit ${TimeoutSeconds}s)"
    $childLog = Join-Path $env:TEMP ("w_" + [guid]::NewGuid().ToString("N") + ".log")

    $child = Start-Process -FilePath "powershell.exe" -PassThru -NoNewWindow `
        -RedirectStandardOutput $childLog -RedirectStandardError "$childLog.err" `
        -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass",
                        "-File", "`"$psScript`"", "-Worker")

    if (-not $child.WaitForExit($TimeoutSeconds * 1000)) {
        Note "  worker exceeded ${TimeoutSeconds}s; killing its process tree"
        Get-Process WINWORD -ErrorAction SilentlyContinue |
            Stop-Process -Force -ErrorAction SilentlyContinue
        Stop-Process -Id $child.Id -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 2
    } else {
        Note ("  worker exited with code " + $child.ExitCode)
    }

    $rendered = $null
    if (Test-Path $childLog) {
        foreach ($line in (Get-Content $childLog -ErrorAction SilentlyContinue)) {
            Note ("    | " + $line)
            if ($line -like "RENDERED=*") { $rendered = $line.Substring(9).Trim() }
        }
    }
    if (Test-Path "$childLog.err") {
        Get-Content "$childLog.err" -ErrorAction SilentlyContinue |
            Select-Object -First 10 | ForEach-Object { Note ("    ! " + $_) }
    }

    if ($rendered -and (Test-Path $rendered) -and
        ((Get-Item $rendered).Length -gt 10000)) {
        Copy-Item $rendered $target -Force
        Remove-Item $rendered -Force -ErrorAction SilentlyContinue
        Note ("wrote $target (" + (Get-Item $target).Length + " bytes)")
        Remove-Item $childLog, "$childLog.err" -Force -ErrorAction SilentlyContinue
        Note "render finished (Word)"
        exit 0
    }
    Note "  no usable PDF from this attempt"
    Remove-Item $childLog, "$childLog.err" -Force -ErrorAction SilentlyContinue
}

Note "all engines failed; manuscript.pdf left unchanged"
exit 1
