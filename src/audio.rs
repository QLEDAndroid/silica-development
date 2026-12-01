use rodio::{buffer::SamplesBuffer, OutputStream, OutputStreamHandle, Sink};
use std::time::Instant;

pub struct AudioPlayer {
    _stream: Option<OutputStream>,
    handle: Option<OutputStreamHandle>,
    sink: Option<Sink>,
    play_started: Option<Instant>,
    play_start_sec: f64,
    play_end_sec: f64,
}

impl AudioPlayer {
    pub fn new() -> Self {
        match OutputStream::try_default() {
            Ok((stream, handle)) => Self {
                _stream: Some(stream),
                handle: Some(handle),
                sink: None,
                play_started: None,
                play_start_sec: 0.0,
                play_end_sec: 0.0,
            },
            Err(_) => Self {
                _stream: None,
                handle: None,
                sink: None,
                play_started: None,
                play_start_sec: 0.0,
                play_end_sec: 0.0,
            },
        }
    }

    pub fn play_slice(&mut self, samples: &[f32], sr: u32, start_sec: f64, end_sec: f64) {
        self.stop();
        let Some(handle) = &self.handle else { return };
        let s0 = ((start_sec.max(0.0) * sr as f64).round() as usize).min(samples.len());
        let s1 = ((end_sec.max(start_sec) * sr as f64).round() as usize).min(samples.len());
        if s1 <= s0 + 16 {
            return;
        }
        let slice = samples[s0..s1].to_vec();
        if let Ok(sink) = Sink::try_new(handle) {
            let source = SamplesBuffer::new(1, sr, slice);
            sink.append(source);
            self.sink = Some(sink);
            self.play_started = Some(Instant::now());
            self.play_start_sec = start_sec;
            self.play_end_sec = end_sec;
        }
    }

    pub fn stop(&mut self) {
        if let Some(sink) = self.sink.take() {
            sink.stop();
        }
        self.play_started = None;
    }

    pub fn is_playing(&self) -> bool {
        self.sink.as_ref().map(|s| !s.empty()).unwrap_or(false)
    }

    pub fn playhead_sec(&self) -> Option<f64> {
        if !self.is_playing() {
            return None;
        }
        let elapsed = self.play_started?.elapsed().as_secs_f64();
        let pos = self.play_start_sec + elapsed;
        if pos <= self.play_end_sec {
            Some(pos)
        } else {
            None
        }
    }
}
