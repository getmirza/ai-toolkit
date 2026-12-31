// Persian speech recognition worker for stt-shenava (Shenava Rizeh v1.5 on the tinyasr engine, GPL-3.0-or-later).
//
// usage: rizeh-worker MODEL.tzf SILERO_VAD.onnx THREADS
// stdin : one line per job, the path of a raw 16 kHz mono signed 16-bit little-endian file
// stdout: one JSON line per job: {"text": "...", "words": [["word", start, end], ...]}
//         or {"error": "..."}; a line "ready" is printed once after the model is loaded.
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

fn transcribe(models: &tinyasr::Models, path: &str) -> Result<String, String> {
    let audio = read_pcm(path)?;
    let mut text = String::new();
    let mut words = Vec::<String>::new();
    for piece in tinyasr::Transcription::new(models, &audio, &["fa"], 4) {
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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 4 {
        eprintln!("usage: rizeh-worker MODEL.tzf SILERO_VAD.onnx THREADS");
        std::process::exit(2);
    }
    let asr = std::fs::read(&a[1]).expect("read model");
    let vad = std::fs::read(&a[2]).expect("read vad");
    let mut models = tinyasr::Models::load(tinyasr::Files { asr: &asr, vad: &vad }).expect("load models");
    models.set_threads(a[3].parse().expect("threads"));
    let mut out = std::io::stdout().lock();
    writeln!(out, "ready").unwrap();
    out.flush().unwrap();
    for line in std::io::stdin().lock().lines() {
        let path = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let reply = match transcribe(&models, path.trim()) {
            Ok(j) => j,
            Err(e) => format!("{{\"error\":{}}}", json_str(&e)),
        };
        writeln!(out, "{reply}").unwrap();
        out.flush().unwrap();
    }
}
