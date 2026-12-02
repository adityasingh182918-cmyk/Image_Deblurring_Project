# Windows-only visualization fallback for systems without Python/Matplotlib.
param([string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path, [int]$Count = 5)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$ProjectRoot = [System.IO.Path]::GetFullPath($ProjectRoot)
$reportPath = Join-Path $ProjectRoot 'reports\dataset_inspection.json'
if (!(Test-Path -LiteralPath $reportPath)) { throw 'Run inspect_dataset_fallback.ps1 first.' }
$payload = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
$dataset = $payload.dataset_root
$candidates = [System.Collections.Generic.List[object]]::new()
foreach ($split in @('train','test')) {
    foreach ($seq in $payload.sequences.$split) {
        $blur = @{}; $sharp = @{}; $gamma = @{}
        foreach ($im in $seq.images.blur) { if ($im.ok) { $blur[[System.IO.Path]::GetFileNameWithoutExtension($im.name).ToLowerInvariant()] = $im } }
        foreach ($im in $seq.images.sharp) { if ($im.ok) { $sharp[[System.IO.Path]::GetFileNameWithoutExtension($im.name).ToLowerInvariant()] = $im } }
        foreach ($im in $seq.images.blur_gamma) { if ($im.ok) { $gamma[[System.IO.Path]::GetFileNameWithoutExtension($im.name).ToLowerInvariant()] = $im } }
        foreach ($stem in $blur.Keys) {
            if ($sharp.ContainsKey($stem) -and $blur[$stem].dimensions -eq $sharp[$stem].dimensions) {
                $candidates.Add([pscustomobject]@{split=$split;sequence=$seq.sequence;stem=$stem;blur=$blur[$stem].name;sharp=$sharp[$stem].name;gamma=$(if($gamma.ContainsKey($stem)){$gamma[$stem].name}else{$null})})
            }
        }
    }
}
if (!$candidates.Count) { throw 'No valid readable blur/sharp pairs are available.' }
$output = Join-Path $ProjectRoot 'results\visualizations'
New-Item -ItemType Directory -Path $output -Force | Out-Null
$take = [Math]::Min([Math]::Max(1,$Count),$candidates.Count)
$font = [System.Drawing.Font]::new('Arial', 14, [System.Drawing.FontStyle]::Regular)
$brush = [System.Drawing.SolidBrush]::new([System.Drawing.Color]::Black)
$white = [System.Drawing.SolidBrush]::new([System.Drawing.Color]::White)
for ($i=0; $i -lt $take; $i++) {
    $c = $candidates[$i]
    $seq = Join-Path (Join-Path (Join-Path $dataset $c.split) $c.sequence) ''
    $paths = @(@{label='Blur input';path=(Join-Path $seq "blur\$($c.blur)")})
    if ($c.gamma) { $paths += @{label='Gamma blur';path=(Join-Path $seq "blur_gamma\$($c.gamma)")} }
    $paths += @{label='Sharp target';path=(Join-Path $seq "sharp\$($c.sharp)")}
    $canvas = [System.Drawing.Bitmap]::new(1500,340)
    $graphics = [System.Drawing.Graphics]::FromImage($canvas)
    $graphics.Clear([System.Drawing.Color]::White)
    for ($j=0; $j -lt $paths.Count; $j++) {
        $graphics.DrawString($paths[$j].label,$font,$brush,[single]($j*500+12),[single]8)
        $img = [System.Drawing.Image]::FromFile($paths[$j].path)
        try { $graphics.DrawImage($img,[single]($j*500+10),[single]34,[single]480,[single]270) } finally { $img.Dispose() }
    }
    $graphics.DrawString("$($c.split)/$($c.sequence) — $($c.stem)",$font,$brush,10,312)
    $file = Join-Path $output ('{0:D2}_{1}_{2}_{3}.png' -f ($i+1),$c.split,$c.sequence,$c.stem)
    $canvas.Save($file,[System.Drawing.Imaging.ImageFormat]::Png)
    $graphics.Dispose(); $canvas.Dispose()
}
$font.Dispose();$brush.Dispose();$white.Dispose()
Write-Output "Saved $take comparison image(s) to $output"
