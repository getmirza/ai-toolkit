// Speech recognition worker for stt-shenava, on the tinyasr engine (Telegram's TinyASR, Apache-2.0).
//
// usage: tiny-worker MODEL.tzf SILERO_VAD.onnx THREADS LANG
//        stdin : one line per job, the path of a raw 16 kHz mono signed 16-bit little-endian file
//        stdout: one JSON line per job: {"text": "...", "words": [["word", start, end], ...]}
// usage: tiny-worker lid TINYLID.bin SILERO_VAD.onnx THREADS
//        stdin : as above
//        stdout: one JSON line per job: {"speech": seconds, "top": [["fa", 0.97], ...]} (best five)
// A failed job answers {"error": "..."}; a line "ready" is printed once after the model is loaded.
use std::io::{BufRead, Write};

fn json_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn read_pcm(path: &str) -> Result<Vec<f32>, String> {
    let b = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    Ok(b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect())
}

fn transcribe(models: &tinyasr::Models, lang: &str, path: &str) -> Result<String, String> {
    let audio = read_pcm(path)?;
    let mut text = String::new();
    let mut words = Vec::<String>::new();
    let mut job = tinyasr::Transcription::new(models, lang, tinyasr::DEFAULT_BEAM)?;
    job.push(&audio);
    job.finish();
    for piece in job {
        for w in piece {
            if !text.is_empty() && !w.join {
                text.push(' ');
            }
            text.push_str(&w.text);
            words.push(format!("[{},{:.2},{:.2}]", json_str(&w.text), w.start, w.end));
        }
    }
    Ok(format!("{{\"text\":{},\"words\":[{}]}}", json_str(&text), words.join(",")))
}

fn identify(lid: &tinyasr::lid::Model, path: &str) -> Result<String, String> {
    let audio = read_pcm(path)?;
    let speech = lid.speech(&audio).unwrap_or_default();
    let mut top = Vec::new();
    if !speech.is_empty() {
        let probs = lid.predict_parallel(&speech, tinyasr::lid::Mode::Exact);
        top = lid.top(&probs, 5).iter().map(|(l, p)| format!("[{},{p:.4}]", json_str(l))).collect();
    }
    let seconds = speech.len() as f32 / tinyasr::SAMPLE_RATE as f32;
    Ok(format!("{{\"speech\":{seconds:.2},\"top\":[{}]}}", top.join(",")))
}

fn serve(job: impl Fn(&str) -> Result<String, String>) {
    let mut out = std::io::stdout().lock();
    writeln!(out, "ready").unwrap();
    out.flush().unwrap();
    for line in std::io::stdin().lock().lines() {
        let Ok(path) = line else { break };
        let reply = job(path.trim()).unwrap_or_else(|e| format!("{{\"error\":{}}}", json_str(&e)));
        writeln!(out, "{reply}").unwrap();
        out.flush().unwrap();
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 5 {
        eprintln!("usage: tiny-worker MODEL.tzf SILERO_VAD.onnx THREADS LANG | tiny-worker lid TINYLID.bin SILERO_VAD.onnx THREADS");
        std::process::exit(2);
    }
    if a[1] == "lid" {
        let mut lid = tinyasr::lid::Model::from_file(&a[2]).expect("load tinylid");
        lid.set_vad(&std::fs::read(&a[3]).expect("read vad")).expect("load vad");
        lid.set_threads(a[4].parse().expect("threads"));
        serve(|path| identify(&lid, path));
    } else {
        let mut models = tinyasr::Models::load_file(&a[1], &a[2]).expect("load models");
        models.set_threads(a[3].parse().expect("threads"));
        serve(|path| transcribe(&models, &a[4], path));
    }
}
