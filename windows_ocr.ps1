# JSON-lines worker for the Windows OCR engine. Requests contain base64-encoded PNG bytes.
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Length -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1

function Await-Result($Operation, [type]$ResultType) {
    $task = $asTask.MakeGenericMethod($ResultType).Invoke($null, @($Operation))
    return $task.GetAwaiter().GetResult()
}

$decoderType = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$bitmapType = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$resultType = [Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime]
$language = [Windows.Globalization.Language, Windows.Foundation, ContentType=WindowsRuntime]::new('en-US')
$engine = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]::TryCreateFromLanguage($language)
if ($null -eq $engine) { throw 'Windows OCR requires the English (United States) OCR language.' }

while ($null -ne ($request = [Console]::ReadLine())) {
    try {
        $bytes = [Convert]::FromBase64String((ConvertFrom-Json -InputObject $request))
        $stream = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]::new()
        try {
            $writer = [Windows.Storage.Streams.DataWriter, Windows.Storage.Streams, ContentType=WindowsRuntime]::new($stream)
            try {
                $writer.WriteBytes($bytes)
                $null = Await-Result ($writer.StoreAsync()) ([uint32])
            } finally {
                $null = $writer.DetachStream()
                $writer.Dispose()
            }
            $stream.Seek(0)
            $decoder = Await-Result ($decoderType::CreateAsync($stream)) $decoderType
            $bitmap = Await-Result ($decoder.GetSoftwareBitmapAsync()) $bitmapType
            try {
                $result = Await-Result ($engine.RecognizeAsync($bitmap)) $resultType
                $words = @(
                    foreach ($line in $result.Lines) {
                        foreach ($word in $line.Words) {
                            $box = $word.BoundingRect
                            @{ text = $word.Text; x = $box.X; y = $box.Y; w = $box.Width; h = $box.Height }
                        }
                    }
                )
                [Console]::WriteLine((ConvertTo-Json -Compress -InputObject @{ words = $words }))
            } finally { $bitmap.Dispose() }
        } finally { $stream.Dispose() }
    } catch {
        [Console]::WriteLine((ConvertTo-Json -Compress -InputObject @{ error = $_.Exception.Message }))
    }
}
