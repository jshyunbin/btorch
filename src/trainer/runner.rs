use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::io::{BufRead, BufReader};
use std::thread;

#[derive(Debug)]
pub enum TrainUpdate {
    Log(String),
    Epoch { epoch: usize, loss: f32 },
    Done,
    Error(String),
}

pub struct TrainJob {
    pub child: Child,
    pub rx: Receiver<TrainUpdate>,
}

impl TrainJob {
    /// Launch Python training on a generated script written to a temp path.
    pub fn spawn(script_code: &str) -> Result<Self, String> {
        // Write script to temp file
        let tmp_path = std::env::temp_dir().join("btorch_train.py");
        std::fs::write(&tmp_path, script_code)
            .map_err(|e| format!("Failed to write script: {}", e))?;

        let mut child = Command::new("python3")
            .arg(&tmp_path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Failed to spawn python3: {}", e))?;

        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();

        let (tx, rx) = mpsc::channel::<TrainUpdate>();
        let tx2 = tx.clone();

        // Stdout reader thread
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                match line {
                    Ok(l) => {
                        if let Some(update) = parse_epoch_line(&l) {
                            let _ = tx.send(update);
                        } else {
                            let _ = tx.send(TrainUpdate::Log(l));
                        }
                    }
                    Err(_) => break,
                }
            }
            let _ = tx.send(TrainUpdate::Done);
        });

        // Stderr reader thread
        thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines() {
                if let Ok(l) = line {
                    let _ = tx2.send(TrainUpdate::Error(l));
                }
            }
        });

        Ok(TrainJob { child, rx })
    }

    /// Non-blocking poll for new training updates.
    pub fn poll(&self) -> Vec<TrainUpdate> {
        let mut updates = Vec::new();
        while let Ok(u) = self.rx.try_recv() {
            updates.push(u);
        }
        updates
    }
}

/// Parse lines like `epoch=5 loss=0.3421`
fn parse_epoch_line(line: &str) -> Option<TrainUpdate> {
    if !line.starts_with("epoch=") {
        return None;
    }
    let mut epoch = None;
    let mut loss = None;
    for part in line.split_whitespace() {
        if let Some(v) = part.strip_prefix("epoch=") {
            epoch = v.parse::<usize>().ok();
        } else if let Some(v) = part.strip_prefix("loss=") {
            loss = v.parse::<f32>().ok();
        }
    }
    Some(TrainUpdate::Epoch {
        epoch: epoch?,
        loss: loss?,
    })
}
