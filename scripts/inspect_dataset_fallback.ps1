# Windows-only execution fallback for systems without Python. Uses GDI+ to
# decode each image and writes the same reports consumed by visualize_dataset.py.
param([string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path)
$ErrorActionPreference = 'Stop'
$ProjectRoot = [System.IO.Path]::GetFullPath($ProjectRoot)
$Dataset = Join-Path $ProjectRoot 'GOPRO_Large'
if (!(Test-Path (Join-Path $Dataset 'train')) -or !(Test-Path (Join-Path $Dataset 'test'))) {
    $Dataset = Join-Path $ProjectRoot 'dataset\GOPRO_Large'
}
if (!(Test-Path (Join-Path $Dataset 'train')) -or !(Test-Path (Join-Path $Dataset 'test'))) {
    throw "Could not find GOPRO_Large with train and test under $ProjectRoot"
}
Add-Type -AssemblyName System.Drawing
$ImageExtensions = @('.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp','.gif','.ppm','.pgm')
$Modalities = @('blur','blur_gamma','sharp')
$all = [ordered]@{}
$summaries = [ordered]@{}
$supported = @{}
foreach ($ext in $ImageExtensions) { $supported[$ext] = $true }

foreach ($split in @('train','test')) {
    $seqResults = [System.Collections.Generic.List[object]]::new()
    $seqDirs = @(Get-ChildItem -LiteralPath (Join-Path $Dataset $split) -Directory | Sort-Object Name)
    foreach ($seqDir in $seqDirs) {
        $records = [ordered]@{}
        $counts = [ordered]@{}
        $unsupported = [ordered]@{}
        $duplicates = [System.Collections.Generic.List[string]]::new()
        foreach ($modality in $Modalities) {
            $map = @{}
            $items = [System.Collections.Generic.List[object]]::new()
            $folder = Join-Path $seqDir.FullName $modality
            $count = 0
            if (Test-Path -LiteralPath $folder) {
                foreach ($file in Get-ChildItem -LiteralPath $folder -File | Sort-Object Name) {
                    $ext = $file.Extension.ToLowerInvariant()
                    if (!$supported.ContainsKey($ext)) {
                        if (!$unsupported.Contains($modality)) { $unsupported[$modality] = [System.Collections.Generic.List[string]]::new() }
                        $unsupported[$modality].Add($file.Name)
                        continue
                    }
                    $count++
                    $record = [ordered]@{name=$file.Name;format=$ext.TrimStart('.');ok=$false}
                    $img = $null
                    try {
                        $img = [System.Drawing.Image]::FromFile($file.FullName)
                        $null = $img.GetPixel(0,0)
                        $mode = $img.PixelFormat.ToString()
                        $channels = if ($mode -match '32|Argb|PArgb') { 4 } elseif ($mode -match '8bppIndexed') { 1 } else { 3 }
                        $record.ok = $true; $record.width = $img.Width; $record.height = $img.Height
                        $record.dimensions = "$($img.Width)x$($img.Height)"; $record.mode = $mode
                        $record.channels = $channels; $record.pil_format = $ext.TrimStart('.').ToUpperInvariant()
                    } catch {
                        $record.error = $_.Exception.Message
                    } finally { if ($img) { $img.Dispose() } }
                    $stem = [System.IO.Path]::GetFileNameWithoutExtension($file.Name).ToLowerInvariant()
                    if (!$map.ContainsKey($stem)) { $map[$stem] = [System.Collections.Generic.List[object]]::new() }
                    $map[$stem].Add([pscustomobject]$record)
                    $items.Add([pscustomobject]$record)
                }
            }
            foreach ($key in @($map.Keys)) { if ($map[$key].Count -gt 1) { foreach ($entry in $map[$key]) { $duplicates.Add("$modality/$($entry.name)") } } }
            $records[$modality] = @{map=$map;items=@($items)}
            $counts[$modality] = $count
        }
        $blurMap = $records.blur.map; $sharpMap = $records.sharp.map
        $missingSharp = @($blurMap.Keys | Where-Object { !$sharpMap.ContainsKey($_) } | Sort-Object)
        $missingBlur = @($sharpMap.Keys | Where-Object { !$blurMap.ContainsKey($_) } | Sort-Object)
        $mismatches = [System.Collections.Generic.List[string]]::new()
        $validPairs = 0
        foreach ($stem in @($blurMap.Keys | Where-Object { $sharpMap.ContainsKey($_) })) {
            $b = $blurMap[$stem][0]; $s = $sharpMap[$stem][0]
            if ($b.ok -and $s.ok -and $b.dimensions -eq $s.dimensions -and $blurMap[$stem].Count -eq 1 -and $sharpMap[$stem].Count -eq 1) { $validPairs++ }
            elseif ($b.ok -and $s.ok -and $b.dimensions -ne $s.dimensions) { $mismatches.Add("${stem}: blur=$($b.dimensions), sharp=$($s.dimensions)") }
        }
        $corrupt = [System.Collections.Generic.List[string]]::new()
        foreach ($modality in $Modalities) { foreach ($entry in $records[$modality].items) { if (!$entry.ok) { $corrupt.Add("$modality/$($entry.name) ($($entry.error))") } } }
        $dims = @($records.Values | ForEach-Object { $_.items } | Where-Object ok | Select-Object -ExpandProperty dimensions -Unique | Sort-Object)
        $formats = @($records.Values | ForEach-Object { $_.items } | Select-Object -ExpandProperty format -Unique | Sort-Object)
        $issues = [System.Collections.Generic.List[string]]::new()
        foreach ($modality in $Modalities) { if (!(Test-Path (Join-Path $seqDir.FullName $modality))) { $issues.Add("missing folder $modality/") } }
        if ($missingSharp.Count -or $missingBlur.Count) { $issues.Add("unpaired blur/sharp files ($($missingSharp.Count + $missingBlur.Count) filename(s))") }
        if ($corrupt.Count) { $issues.Add("$($corrupt.Count) unreadable image(s)") }
        if ($mismatches.Count) { $issues.Add("$($mismatches.Count) blur/sharp dimension mismatch(es)") }
        if ($duplicates.Count) { $issues.Add("$($duplicates.Count) duplicate stem file(s)") }
        $images = [ordered]@{}; foreach ($modality in $Modalities) { $images[$modality] = $records[$modality].items }
        $seqResults.Add([pscustomobject]@{
            split=$split; sequence=$seqDir.Name; counts=$counts; valid_pairs=$validPairs
            missing_sharp=$missingSharp; missing_blur=$missingBlur; duplicates=@($duplicates)
            unsupported_files=$unsupported; corrupted=@($corrupt); dimension_mismatches=@($mismatches)
            dimensions=$dims; formats=$formats; issues=@($issues); images=$images
        })
    }
    $all[$split] = @($seqResults)
}

function Make-Summary($seqs) {
    $resolution = @{}; $format = @{}; $channel = @{}
    $s = [ordered]@{sequences=$seqs.Count;blur_images=0;sharp_images=0;gamma_images=0;valid_pairs=0;missing_pairs=0;duplicate_files=0;corrupted_images=0;sequences_with_missing_files=0;sequences_with_inconsistent_dimensions=0;resolution_distribution=@{};format_distribution=@{};channel_distribution=@{};total_images=0;valid_pair_percentage=0.0}
    foreach ($seq in $seqs) {
        $s.blur_images += $seq.counts.blur; $s.sharp_images += $seq.counts.sharp; $s.gamma_images += $seq.counts.blur_gamma
        $s.valid_pairs += $seq.valid_pairs; $s.missing_pairs += $seq.missing_blur.Count + $seq.missing_sharp.Count
        $s.duplicate_files += $seq.duplicates.Count; $s.corrupted_images += $seq.corrupted.Count
        if ($seq.missing_blur.Count -or $seq.missing_sharp.Count -or ($seq.issues | Where-Object { $_ -like 'missing folder*' })) { $s.sequences_with_missing_files++ }
        if ($seq.dimension_mismatches.Count) { $s.sequences_with_inconsistent_dimensions++ }
        foreach ($modality in $Modalities) { foreach ($img in $seq.images[$modality]) { if ($img.ok) { if (!$resolution.ContainsKey($img.dimensions)) {$resolution[$img.dimensions]=0};$resolution[$img.dimensions]++;$key="$($img.mode) ($($img.channels) channels)";if (!$channel.ContainsKey($key)){$channel[$key]=0};$channel[$key]++ };if (!$format.ContainsKey($img.format)){$format[$img.format]=0};$format[$img.format]++ } }
    }
    $s.total_images = $s.blur_images + $s.sharp_images + $s.gamma_images
    $denom = [Math]::Min($s.blur_images,$s.sharp_images); if ($denom) {$s.valid_pair_percentage=[Math]::Round(100*$s.valid_pairs/$denom,4)}
    $s.resolution_distribution=$resolution; $s.format_distribution=$format; $s.channel_distribution=$channel
    return [pscustomobject]$s
}
$summaries.train = Make-Summary $all.train
$summaries.test = Make-Summary $all.test
$summaries.overall = Make-Summary (@($all.train) + @($all.test))

$reportDir = Join-Path $ProjectRoot 'reports'; New-Item -ItemType Directory -Force -Path $reportDir | Out-Null
foreach ($split in @('train','test')) {
    $rows = foreach ($seq in $all[$split]) { [pscustomobject]@{sequence=$seq.sequence;blur=$seq.counts.blur;blur_gamma=$seq.counts.blur_gamma;sharp=$seq.counts.sharp;valid_pairs=$seq.valid_pairs;missing_blur=$seq.missing_blur.Count;missing_sharp=$seq.missing_sharp.Count;duplicates=$seq.duplicates.Count;corrupted=$seq.corrupted.Count;dimension_mismatches=$seq.dimension_mismatches.Count;dimensions=($seq.dimensions -join '; ');issues=($seq.issues -join '; ')} }
    $rows | Export-Csv -LiteralPath (Join-Path $reportDir "${split}_sequences.csv") -NoTypeInformation -Encoding UTF8
}
$statRows = foreach ($split in @('train','test','all')) { foreach ($prop in $summaries[$split].PSObject.Properties) { $value=$prop.Value; if ($value -is [System.Collections.IDictionary]) {$value=$value | ConvertTo-Json -Compress}; [pscustomobject]@{split=$split;metric=$prop.Name;value=$value} } }
$statRows | Export-Csv -LiteralPath (Join-Path $reportDir 'dataset_statistics.csv') -NoTypeInformation -Encoding UTF8
$gpuName = $null; $gpuMemory = $null
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $gpuInfo = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>$null | Select-Object -First 1)
    if ($gpuInfo -match '^(.+),\s*(\d+)\s*MiB$') { $gpuName = $matches[1].Trim(); $gpuMemory = [int64]$matches[2] * 1MB }
}
$envInfo = [ordered]@{python_version=$null;platform=[System.Environment]::OSVersion.VersionString;pytorch_version=$null;cuda_available=$null;gpu_name=$gpuName;gpu_memory_bytes=$gpuMemory;note='Python/PyTorch unavailable, so PyTorch CUDA availability cannot be queried. nvidia-smi hardware inventory is reported when available. GDI+ fallback performed image checks.'}
$payload = [ordered]@{project_root=$ProjectRoot;dataset_root=$Dataset;train=$summaries.train;test=$summaries.test;overall=$summaries.overall;environment=$envInfo;sequences=$all}
$payload | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath (Join-Path $reportDir 'dataset_inspection.json') -Encoding UTF8

$problemSeqs = @($all.train + $all.test | Where-Object { $_.issues.Count -or $_.corrupted.Count -or $_.unsupported_files.Count })
$status = if ($summaries.overall.valid_pairs -eq 0 -or !$summaries.train.sequences -or !$summaries.test.sequences) {'NOT READY'} elseif ($problemSeqs.Count) {'READY WITH WARNINGS'} else {'READY'}
$lines = [System.Collections.Generic.List[string]]::new()
$lines.Add('# GoPro Dataset Inspection Report'); $lines.Add(''); $lines.Add('## Project overview'); $lines.Add(''); $lines.Add('Stage 1 inspection for NAFNet-SCA. Images were read only.'); $lines.Add(''); $lines.Add("- Project: ``$ProjectRoot``"); $lines.Add("- Dataset: ``$Dataset``"); $lines.Add('- Primary pairs: `blur/` input to `sharp/` target, matched by filename stem.'); $lines.Add('- `blur_gamma/` is inspected separately and excluded from primary pairs.'); $lines.Add(''); $lines.Add('## Dataset structure'); $lines.Add(''); $lines.Add('Detected root structure: `GOPRO_Large/{train,test}/<sequence>/{blur,blur_gamma,sharp}/`.'); $lines.Add(''); $lines.Add('## Split statistics'); $lines.Add(''); $lines.Add('| Split | Sequences | Blur | Sharp | Gamma | Valid pairs | Missing pairs | Duplicate files | Corrupt images | Valid pair rate |'); $lines.Add('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
foreach ($split in @('train','test','overall')) { $x=$summaries[$split];$label=if($split -eq 'overall'){'All'}else{$split};$lines.Add("| $label | $($x.sequences) | $($x.blur_images) | $($x.sharp_images) | $($x.gamma_images) | $($x.valid_pairs) | $($x.missing_pairs) | $($x.duplicate_files) | $($x.corrupted_images) | $($x.valid_pair_percentage)% |") }
$lines.Add('');$lines.Add("Total images across three modalities: **$($summaries.overall.total_images)**.");$lines.Add('');$lines.Add('## Pairing and image properties');$lines.Add('');$lines.Add('Matching is by case-insensitive filename stem within a sequence. Pairs require one unique file on each side, readable images, and matching dimensions. No sorted-position pairing is used.');$lines.Add('');$lines.Add("Resolution distribution: ``$(ConvertTo-Json $summaries.overall.resolution_distribution -Compress)``");$lines.Add('');$lines.Add("Format distribution: ``$(ConvertTo-Json $summaries.overall.format_distribution -Compress)``");$lines.Add('');$lines.Add("Channel distribution: ``$(ConvertTo-Json $summaries.overall.channel_distribution -Compress)``");$lines.Add('');$lines.Add('## Data quality issues');$lines.Add('')
if (!$problemSeqs.Count) {$lines.Add('No pairing, readability, format, or dimension issues were found.')} else { foreach ($seq in $problemSeqs) { $lines.Add("### $($seq.split)/$($seq.sequence)");foreach($issue in $seq.issues){$lines.Add("- $issue")};foreach($kind in @('missing_sharp','missing_blur','dimension_mismatches','duplicates','corrupted')){$vals=$seq.$kind;if($vals.Count){$lines.Add("- $kind`: $($vals -join ', ')")}};$lines.Add('') } }
$lines.Add('## Final dataset readiness assessment');$lines.Add('');$lines.Add("**$status**");$lines.Add('');$lines.Add('READY means all discovered images are readable and pairing/dimensions are consistent. Warnings indicate non-blocking data issues. NOT READY indicates a missing/empty split or no valid pairs.');$lines.Add('');$lines.Add('## Environment');$lines.Add('');$lines.Add('- Python: not installed in the current environment');$lines.Add('- PyTorch: unavailable for inspection');$lines.Add('- PyTorch CUDA availability: not verified (requires Python/PyTorch)');$lines.Add("- NVIDIA GPU: $(if($gpuName){$gpuName}else{'not reported by nvidia-smi'})");$lines.Add("- NVIDIA memory: $(if($gpuMemory){'{0:N0} MiB' -f ($gpuMemory/1MB)}else{'unavailable'})");$lines.Add('- Image decoding: Windows GDI+ (`System.Drawing.Image`)');$lines.Add('');$lines.Add('## Generated files');$lines.Add('');$lines.Add('- `reports/dataset_statistics.csv`');$lines.Add('- `reports/train_sequences.csv`');$lines.Add('- `reports/test_sequences.csv`');$lines.Add('- `reports/dataset_inspection.json`');$lines.Add('')
$lines | Set-Content -LiteralPath (Join-Path $reportDir 'dataset_inspection_report.md') -Encoding UTF8
Write-Output "Dataset=$Dataset`nReadiness=$status`nTrain=$($summaries.train | ConvertTo-Json -Compress)`nTest=$($summaries.test | ConvertTo-Json -Compress)"
