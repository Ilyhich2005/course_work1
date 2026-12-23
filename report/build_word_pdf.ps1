param(
    [Parameter(Mandatory=$true)][string]$DocumentPath,
    [Parameter(Mandatory=$true)][string]$PdfPath,
    [Parameter(Mandatory=$true)][string]$StatsPath
)
$ErrorActionPreference = 'Stop'
if ((Test-Path -LiteralPath $PdfPath) -or (Test-Path -LiteralPath $StatsPath)) {
    throw 'PDF или протокол уже существует; укажите новые пути.'
}
$word = $null
$doc = $null
try {
    # Создаётся собственный экземпляр; открытые документы пользователя не закрываются.
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open($DocumentPath, $false, $false)
    for ($i=0; $i -lt 2; $i++) {
        $doc.Fields.Update() | Out-Null
        foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
        $doc.Repaginate()
    }
    if (!$doc.Bookmarks.Exists('body_start') -or !$doc.Bookmarks.Exists('sources_start')) {
        throw 'Нет закладок границ основного текста.'
    }
    $start = $doc.Bookmarks.Item('body_start').Range
    $sources = $doc.Bookmarks.Item('sources_start').Range
    $startPage = $start.Information(3)
    $sourcesPage = $sources.Information(3)
    $bodyRange = $doc.Range($start.Start, $sources.Start)
    $headings = @()
    foreach ($p in $doc.Paragraphs) {
        if ($p.OutlineLevel -eq 1) {
            $headings += [ordered]@{ title=$p.Range.Text.Trim(); page=$p.Range.Information(3) }
        }
    }
    $stats = [ordered]@{
        renderer='Microsoft Word COM'
        word_version=$word.Version
        total_pages=$doc.ComputeStatistics(2)
        body_start_page=$startPage
        sources_start_page=$sourcesPage
        body_pages=($sourcesPage-$startPage)
        body_words=$bodyRange.ComputeStatistics(0)
        body_characters_with_spaces=$bodyRange.ComputeStatistics(5)
        title_page_included=$false
        headings=$headings
        note='Основной текст: от введения до конца заключения; содержание и источники исключены. Главы начинаются с новой страницы.'
    }
    $doc.Save()
    $doc.ExportAsFixedFormat($PdfPath, 17)
    $stats | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $StatsPath -Encoding UTF8
    $stats | ConvertTo-Json -Depth 6
} finally {
    if ($null -ne $doc) { $doc.Close(0) }
    if ($null -ne $word) { $word.Quit() }
}
