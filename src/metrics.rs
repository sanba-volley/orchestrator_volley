use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use sysinfo::{Pid, ProcessesToUpdate, System};

use crate::stopwatch::Section;

#[derive(Clone, Copy, Debug)]
pub struct GpuStats {
    pub util_pct: i32,
    pub mem_mib: i64,
    pub temp_c: i32,
    pub power_w: f32,
    pub fan_pct: i32,
}

#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub at: Instant,
    pub working_set: u64,
    pub system_used: u64,
    pub gpu: Option<GpuStats>,
}

pub struct MetricsMonitor {
    samples: Arc<Mutex<Vec<Sample>>>,
    running: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl MetricsMonitor {
    pub fn start(interval: Duration) -> Self {
        let samples = Arc::new(Mutex::new(Vec::new()));
        let running = Arc::new(AtomicBool::new(true));
        let handle = {
            let samples = Arc::clone(&samples);
            let running = Arc::clone(&running);
            thread::Builder::new()
                .name("metrics-sampler".into())
                .spawn(move || {
                    let mut sys = System::new();
                    let pid = Pid::from_u32(std::process::id());
                    while running.load(Ordering::Relaxed) {
                        sys.refresh_memory();
                        sys.refresh_processes(ProcessesToUpdate::Some(&[pid]), false);
                        let working_set = sys.process(pid).map(|p| p.memory()).unwrap_or(0);
                        let system_used = sys.used_memory();
                        let gpu = gpu_once();
                        samples
                            .lock()
                            .expect("metrics samples poisoned")
                            .push(Sample {
                                at: Instant::now(),
                                working_set,
                                system_used,
                                gpu,
                            });
                        thread::sleep(interval);
                    }
                })
                .expect("failed to spawn metrics sampler thread")
        };
        Self {
            samples,
            running,
            handle: Some(handle),
        }
    }

    pub fn stop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }

    fn samples(&self) -> Vec<Sample> {
        self.samples.lock().expect("metrics samples poisoned").clone()
    }

    fn gpu_available(&self) -> bool {
        self.samples()
            .iter()
            .any(|s| s.gpu.is_some())
    }
}

fn gpu_once() -> Option<GpuStats> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw,fan.speed",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&output.stdout);
    parse_gpu_line(line.lines().next().unwrap_or(""))
}

fn parse_i32(s: &str) -> i32 {
    s.trim().parse::<i32>().unwrap_or(-1)
}

fn parse_f32(s: &str) -> f32 {
    s.trim().parse::<f32>().unwrap_or(-1.0)
}

fn parse_gpu_line(line: &str) -> Option<GpuStats> {
    let fields: Vec<&str> = line.trim().split(',').map(|s| s.trim()).collect();
    if fields.len() < 5 {
        return None;
    }
    Some(GpuStats {
        util_pct: parse_i32(fields[0]),
        mem_mib: parse_i32(fields[1]) as i64,
        temp_c: parse_i32(fields[2]),
        power_w: parse_f32(fields[3]),
        fan_pct: parse_i32(fields[4]),
    })
}

fn mb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn section_samples<'a>(samples: &'a [Sample], start: Instant, end: Instant) -> Vec<&'a Sample> {
    samples.iter().filter(|s| s.at >= start && s.at <= end).collect()
}

/// Prints the metrics report via info logs.
pub fn report(monitor: &MetricsMonitor, sections: &[Section]) {
    let samples = monitor.samples();
    if samples.is_empty() {
        log::info!("Metrics monitor: no samples collected");
        return;
    }

    let gpu_on = monitor.gpu_available();

    log::info!("==== Metrics report ====");
    log::info!("  Section working set (MB):      min     avg     max");

    for sec in sections {
        let in_section = section_samples(&samples, sec.start, sec.end);
        if in_section.is_empty() {
            log::info!("  {:<28} {:>7} {:>7} {:>7}", sec.name, "-", "-", "-");
            continue;
        }
        let ws: Vec<u64> = in_section.iter().map(|s| s.working_set).collect();
        let min = *ws.iter().min().unwrap();
        let max = *ws.iter().max().unwrap();
        let avg = ws.iter().sum::<u64>() as f64 / ws.len() as f64;
        log::info!(
            "  {:<28} {:>7.1} {:>7.1} {:>7.1}",
            sec.name,
            mb(min),
            mb(avg as u64),
            mb(max)
        );
    }

    let ws: Vec<u64> = samples.iter().map(|s| s.working_set).collect();
    let ws_min = *ws.iter().min().unwrap();
    let ws_max = *ws.iter().max().unwrap();
    let ws_avg = ws.iter().sum::<u64>() as f64 / ws.len() as f64;
    let sys_max = samples.iter().map(|s| s.system_used).max().unwrap();

    log::info!(
        "  Overall working set: min {:.1} MB, avg {:.1} MB, max {:.1} MB",
        mb(ws_min),
        mb(ws_avg as u64),
        mb(ws_max)
    );
    log::info!("  System RAM used peak: {:.1} MB", mb(sys_max));
    log::info!("  Working set over time ({} samples):", ws.len());
    log::info!("    {}", sparkline(&ws));

    if gpu_on {
        log::info!("  ==== GPU utilization (global, nvidia-smi) ====");
        log::info!("  Section                       min     avg     max  memMiB   tempC");
        for sec in sections {
            let in_section = section_samples(&samples, sec.start, sec.end);
            let gpu: Vec<&GpuStats> = in_section.iter().filter_map(|s| s.gpu.as_ref()).collect();
            if gpu.is_empty() {
                log::info!("  {:<28} {:>7} {:>7} {:>7} {:>8} {:>7}", sec.name, "-", "-", "-", "-", "-");
                continue;
            }
            let util: Vec<i32> = gpu.iter().map(|g| g.util_pct).filter(|u| *u >= 0).collect();
            let mem: Vec<i64> = gpu.iter().map(|g| g.mem_mib).collect();
            let temp: Vec<i32> = gpu.iter().map(|g| g.temp_c).filter(|t| *t >= 0).collect();
            let (util_min, util_avg, util_max) = if util.is_empty() {
                (-1, -1.0, -1)
            } else {
                let min = util.iter().min().copied().unwrap();
                let max = util.iter().max().copied().unwrap();
                let avg = util.iter().map(|u| *u as f64).sum::<f64>() / util.len() as f64;
                (min, avg, max)
            };
            let mem_avg = mem.iter().map(|m| *m as f64).sum::<f64>() / mem.len().max(1) as f64;
            let temp_max = temp.iter().max().copied().unwrap_or(-1);
            log::info!(
                "  {:<28} {:>7} {:>7.1} {:>7} {:>8.1} {:>7}",
                sec.name,
                util_min,
                util_avg,
                util_max,
                mem_avg,
                temp_max
            );
        }

        let all_gpu: Vec<&GpuStats> = samples.iter().filter_map(|s| s.gpu.as_ref()).collect();
        let util: Vec<i32> = all_gpu.iter().map(|g| g.util_pct).filter(|u| *u >= 0).collect();
        let mem_peak = all_gpu.iter().map(|g| g.mem_mib).max().unwrap_or(-1);
        let temp_max = all_gpu.iter().map(|g| g.temp_c).filter(|t| *t >= 0).max().unwrap_or(-1);
        let power_max = all_gpu
            .iter()
            .map(|g| g.power_w)
            .filter(|p| *p >= 0.0)
            .fold(0.0f32, f32::max);
        let (util_min, util_avg, util_max) = if util.is_empty() {
            (-1, -1.0, -1)
        } else {
            let min = util.iter().min().copied().unwrap();
            let max = util.iter().max().copied().unwrap();
            let avg = util.iter().map(|u| *u as f64).sum::<f64>() / util.len() as f64;
            (min, avg, max)
        };

        log::info!(
            "  Overall GPU: util min {}%, avg {:.1}%, max {}% | mem peak {} MiB, temp max {}C, power max {:.0}W",
            util_min,
            util_avg,
            util_max,
            mem_peak,
            temp_max,
            power_max
        );
        log::info!("  GPU util over time: {}", sparkline_i32(&util));
    } else {
        log::info!("  GPU: nvidia-smi non disponibile");
    }

    log::info!("===========================");
}

/// Renders a u64 series as an ASCII sparkline (low -> high).
fn sparkline(values: &[u64]) -> String {
    sparkline_impl(values.iter().map(|v| *v as f64).collect())
}

/// Renders an i32 series as an ASCII sparkline (low -> high).
fn sparkline_i32(values: &[i32]) -> String {
    sparkline_impl(values.iter().map(|v| *v as f64).collect())
}

fn sparkline_impl(values: Vec<f64>) -> String {
    const BARS: usize = 60;
    const CHARS: [char; 10] = [' ', '.', ':', '-', '=', '+', '*', '#', '%', '@'];
    if values.is_empty() {
        return String::new();
    }
    let min = values.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let range = (max - min).max(1.0);
    let n = values.len();
    let bucket_size = (n as f64 / BARS as f64).ceil().max(1.0) as usize;

    let mut line = String::new();
    let mut i = 0;
    while i < n {
        let end = (i + bucket_size).min(n);
        let peak = values[i..end].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let idx = (((peak - min) / range) * (CHARS.len() - 1) as f64).round() as usize;
        line.push(CHARS[idx.min(CHARS.len() - 1)]);
        i = end;
    }
    line
}

/// Writes raw sample data and per-section summary to CSV files in the output dir.
pub fn export_csv(
    monitor: &MetricsMonitor,
    sections: &[Section],
    out_dir: &str,
    prefix: &str,
) -> anyhow::Result<()> {
    let samples = monitor.samples();
    let t0 = samples.first().map(|s| s.at).unwrap_or_else(Instant::now);

    let mut rows = Vec::with_capacity(samples.len());
    for s in &samples {
        let t_ms = s.at.duration_since(t0).as_millis();
        let section = sections
            .iter()
            .find(|sec| s.at >= sec.start && s.at <= sec.end)
            .map(|sec| sec.name)
            .unwrap_or("startup");
        let (gpu_util, gpu_mem, gpu_temp, gpu_power, gpu_fan) = match s.gpu {
            Some(g) => (g.util_pct, g.mem_mib, g.temp_c, g.power_w, g.fan_pct),
            None => (-1, -1, -1, -1.0, -1),
        };
        rows.push(format!(
            "{},{},{:.1},{:.1},{},{},{},{:.1},{}",
            t_ms,
            section,
            mb(s.working_set),
            mb(s.system_used),
            gpu_util,
            gpu_mem,
            gpu_temp,
            gpu_power,
            gpu_fan,
        ));
    }

    let samples_path = format!("{}/{}_perf_samples.csv", out_dir, prefix);
    let mut csv = String::from(
        "t_ms,section,ws_mb,sys_mb,gpu_util_pct,gpu_mem_mib,gpu_temp_c,gpu_power_w,gpu_fan_pct\n",
    );
    csv.push_str(&rows.join("\n"));
    csv.push('\n');
    std::fs::write(&samples_path, csv)?;
    log::info!("Saved {}", samples_path);

    let mut gpu_rows = Vec::with_capacity(samples.len());
    for s in &samples {
        let t_ms = s.at.duration_since(t0).as_millis();
        let section = sections
            .iter()
            .find(|sec| s.at >= sec.start && s.at <= sec.end)
            .map(|sec| sec.name)
            .unwrap_or("startup");
        let (gpu_util, gpu_mem) = match s.gpu {
            Some(g) => (g.util_pct, g.mem_mib),
            None => (-1, -1),
        };
        gpu_rows.push(format!("{},{},{},{}", t_ms, section, gpu_util, gpu_mem));
    }

    let gpu_path = format!("{}/{}_perf_gpu.csv", out_dir, prefix);
    let mut csv = String::from("t_ms,section,gpu_util_pct,gpu_mem_mib\n");
    csv.push_str(&gpu_rows.join("\n"));
    csv.push('\n');
    std::fs::write(&gpu_path, csv)?;
    log::info!("Saved {}", gpu_path);

    let mut sec_rows = Vec::with_capacity(sections.len());
    for sec in sections {
        let in_section = section_samples(&samples, sec.start, sec.end);
        let ws: Vec<u64> = in_section.iter().map(|s| s.working_set).collect();
        let gpu: Vec<&GpuStats> = in_section.iter().filter_map(|s| s.gpu.as_ref()).collect();
        let ws_min = ws.iter().min().copied().unwrap_or(0);
        let ws_max = ws.iter().max().copied().unwrap_or(0);
        let ws_avg = ws.iter().sum::<u64>() as f64 / ws.len().max(1) as f64;
        let util: Vec<i32> = gpu.iter().map(|g| g.util_pct).filter(|u| *u >= 0).collect();
        let mem: Vec<i64> = gpu.iter().map(|g| g.mem_mib).collect();
        let util_avg = util.iter().map(|u| *u as f64).sum::<f64>() / util.len().max(1) as f64;
        let util_max = util.iter().max().copied().unwrap_or(-1);
        let mem_avg = mem.iter().map(|m| *m as f64).sum::<f64>() / mem.len().max(1) as f64;
        let mem_max = mem.iter().max().copied().unwrap_or(-1);
        sec_rows.push(format!(
            "{},{:.1},{:.1},{:.1},{:.1},{:.1},{},{:.1},{}",
            sec.name,
            sec.duration.as_secs_f64() * 1000.0,
            mb(ws_min),
            mb(ws_avg as u64),
            mb(ws_max),
            util_avg,
            util_max,
            mem_avg,
            mem_max,
        ));
    }

    let sections_path = format!("{}/{}_perf_sections.csv", out_dir, prefix);
    let mut csv = String::from(
        "section,duration_ms,ws_min_mb,ws_avg_mb,ws_max_mb,gpu_util_avg,gpu_util_max,gpu_mem_avg_mib,gpu_mem_max_mib\n",
    );
    csv.push_str(&sec_rows.join("\n"));
    csv.push('\n');
    std::fs::write(&sections_path, csv)?;
    log::info!("Saved {}", sections_path);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stopwatch::Section;
    use std::fs;

    #[test]
    fn gpu_line_parsing() {
        let g = parse_gpu_line("0, 512, 44, 11.48, [N/A]").unwrap();
        assert_eq!(g.util_pct, 0);
        assert_eq!(g.mem_mib, 512);
        assert_eq!(g.temp_c, 44);
        assert_eq!(g.power_w, 11.48);
        assert_eq!(g.fan_pct, -1);
        assert!(parse_gpu_line("").is_none());
        assert!(parse_gpu_line("not enough,fields").is_none());
    }

    #[test]
    fn monitor_and_export_smoke() {
        let mut m = MetricsMonitor::start(Duration::from_millis(50));
        std::thread::sleep(Duration::from_millis(600));
        let start = Instant::now() - Duration::from_millis(200);
        m.stop();

        let secs = vec![Section {
            name: "test",
            duration: Duration::from_millis(300),
            start,
            end: Instant::now(),
        }];

        let dir = std::env::temp_dir().join("metrics_smoke");
        fs::create_dir_all(&dir).unwrap();
        export_csv(&m, &secs, dir.to_str().unwrap(), "smoke").unwrap();

        let samples_csv = fs::read_to_string(dir.join("smoke_perf_samples.csv")).unwrap();
        let sections_csv = fs::read_to_string(dir.join("smoke_perf_sections.csv")).unwrap();
        let gpu_csv = fs::read_to_string(dir.join("smoke_perf_gpu.csv")).unwrap();
        assert!(samples_csv.starts_with("t_ms,section,"));
        assert!(sections_csv.starts_with("section,duration_ms,"));
        assert!(gpu_csv.starts_with("t_ms,section,gpu_util_pct,gpu_mem_mib"));
        assert!(samples_csv.contains("test"));
        assert!(gpu_csv.contains("test"));
        fs::remove_dir_all(&dir).ok();
    }
}