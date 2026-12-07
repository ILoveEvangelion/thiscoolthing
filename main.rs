use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use eframe::egui;

const CHUNK_WORDS: usize = 1000;

fn meanStd(v: &[f64]) -> (f64, f64) {
    if v.is_empty() {
        return (0.0, 0.0);
    }

    let m = v.iter().sum::<f64>() / v.len() as f64;
    let var = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64;

    (m, var.sqrt())
}

fn argMax(scores: &[f64]) -> usize {
    scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn argMin(scores: &[f64]) -> usize {
    scores
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !(c.is_alphanumeric() || c == '\''))
        .filter(|w| !w.is_empty())
        .map(String::from)
        .collect()
}

fn chunkWords(n: usize) -> Vec<(usize, usize)> {
    if n == 0 {
        return Vec::new();
    }

    let k = ((n + CHUNK_WORDS / 2) / CHUNK_WORDS).max(1);

    (0..k).map(|i| (i * n / k, (i + 1) * n / k)).collect()
}

fn fnv(window: &[char]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;

    for &c in window {
        h ^= c as u32;
        h = h.wrapping_mul(16_777_619);
    }

    h
}

fn ngramCounts(text: &str) -> Vec<(u32, u32)> {
    let chars: Vec<char> = text.to_lowercase().chars().collect();
    let mut m: HashMap<u32, u32> = HashMap::new();

    for n in 3..=5 {
        if chars.len() < n {
            continue;
        }

        for w in chars.windows(n) {
            *m.entry(fnv(w)).or_insert(0) += 1;
        }
    }

    let mut v: Vec<(u32, u32)> = m.into_iter().collect();
    v.sort_unstable();

    v
}


const MATCH_MOSTFREQUENTERS: usize = 300;
const TOLERANCE: f64 = 2.25;
const MERGE_CAP: f64 = 1.8;


struct RawChunk {
    n_tokens: usize,
    counts: HashMap<String, u32>,
    ngrams: Vec<(u32, u32)>,
}

fn process(text: &str) -> Vec<RawChunk> {
    let ws: Vec<&str> = text.split_whitespace().collect();

    chunkWords(ws.len())
        .into_iter()
        .map(|(a, b)| {
            let t = ws[a..b].join(" ");
            let toks = words(&t);

            let mut counts: HashMap<String, u32> = HashMap::new();
            for w in &toks {
                *counts.entry(w.clone()).or_insert(0) += 1;
            }

            RawChunk {
                n_tokens: toks.len(),
                counts,
                ngrams: ngramCounts(&t),
            }
        })
        .collect()
}

struct ChunkFeat {
    z: Vec<f64>,
    tf: Vec<(u32, f32)>,
}

struct Engine {
    feats: HashMap<usize, Vec<ChunkFeat>>,
}

fn newEngine(docs: &[Doc]) -> Engine {
    let all: Vec<(usize, &RawChunk)> = docs
        .iter()
        .flat_map(|d| d.chunks.iter().map(move |c| (d.id, c)))
        .collect();
    let n = all.len();

    let mut feats: HashMap<usize, Vec<ChunkFeat>> = HashMap::new();
    if n == 0 {
        return Engine { feats };
    }

    // most frequent words across everything
    let mut totals: HashMap<&str, u64> = HashMap::new();
    for (_, c) in &all {
        for (w, &k) in &c.counts {
            *totals.entry(w.as_str()).or_insert(0) += k as u64;
        }
    }

    let mut ranked: Vec<(&str, u64)> = totals.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));

    let mfw: Vec<&str> = ranked.iter().take(MATCH_MOSTFREQUENTERS).map(|r| r.0).collect();
    let dim = mfw.len();

    // relative frequencies per chunk
    let rows: Vec<Vec<f64>> = all
        .iter()
        .map(|(_, c)| {
            let t = c.n_tokens.max(1) as f64;
            mfw.iter()
                .map(|w| c.counts.get(*w).copied().unwrap_or(0) as f64 / t)
                .collect()
        })
        .collect();

    // per-word mean and standard deviation
    let mut mean = vec![0.0; dim];
    let mut sd = vec![1.0; dim];
    for j in 0..dim {
        let col: Vec<f64> = rows.iter().map(|r| r[j]).collect();
        let (m, s) = meanStd(&col);

        mean[j] = m;
        sd[j] = if s < 1e-9 { 1.0 } else { s };
    }

    // document frequency of n-grams
    let mut df: HashMap<u32, u32> = HashMap::new();
    for (_, c) in &all {
        for &(g, _) in &c.ngrams {
            *df.entry(g).or_insert(0) += 1
        }
    }

    let min_df: u32 = if n >= 6 {
        3
    } else if n >= 2 {
        2
    } else {
        1
    };
    let nf = n as f64;

    // build features
    for (i, (id, c)) in all.iter().enumerate() {
        let z: Vec<f64> = rows[i]
            .iter()
            .enumerate()
            .map(|(j, x)| (x - mean[j]) / sd[j])
            .collect();

        let mut tf: Vec<(u32, f32)> = c
            .ngrams
            .iter()
            .filter_map(|&(g, k)| {
                let d = *df.get(&g)?;
                if d < min_df {
                    return None;
                }

                let idf = ((1.0 + nf) / (1.0 + d as f64)).ln() + 1.0;
                Some((g, ((1.0 + (k as f64).ln()) * idf) as f32))
            })
            .collect();

        let norm = tf.iter().map(|x| (x.1 as f64).powi(2)).sum::<f64>().sqrt();
        if norm > 0.0 {
            for x in tf.iter_mut() {
                x.1 = (x.1 as f64 / norm) as f32;
            }
        }

        feats.entry(*id).or_insert_with(Vec::new).push(ChunkFeat { z, tf });
    }

    Engine { feats }
}

fn sdot(a: &[(u32, f32)], b: &[(u32, f32)]) -> f64 {
    let (mut i, mut j, mut s) = (0usize, 0usize, 0.0f64);

    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                s += a[i].1 as f64 * b[j].1 as f64;
                i += 1;
                j += 1;
            }
        }
    }

    s
}

struct Profile {
    z: Vec<f64>,
    tf: Vec<(u32, f32)>,
}

fn getProfile(chunks: &[&ChunkFeat]) -> Option<Profile> {
    if chunks.is_empty() {
        return None;
    }

    let dim = chunks[0].z.len();
    let mut z = vec![0.0; dim];
    let mut acc: HashMap<u32, f32> = HashMap::new();

    for c in chunks {
        for (a, b) in z.iter_mut().zip(&c.z) {
            *a += b;
        }
        for &(g, w) in &c.tf {
            *acc.entry(g).or_insert(0.0) += w;
        }
    }

    let n = chunks.len() as f64;
    for a in z.iter_mut() {
        *a /= n;
    }

    let mut tf: Vec<(u32, f32)> = acc.into_iter().collect();
    tf.sort_unstable_by_key(|x| x.0);

    let norm = tf.iter().map(|x| (x.1 as f64).powi(2)).sum::<f64>().sqrt();
    if norm > 0.0 {
        for x in tf.iter_mut() {
            x.1 = (x.1 as f64 / norm) as f32;
        }
    }

    Some(Profile { z, tf })
}

fn measure(c: &ChunkFeat, p: &Profile) -> (f64, f64) {
    let d = if c.z.is_empty() {
        0.0
    } else {
        c.z.iter().zip(&p.z).map(|(a, b)| (a - b).abs()).sum::<f64>() / c.z.len() as f64
    };

    (d, sdot(&c.tf, &p.tf))
}

fn getChunks(eng: &Engine, id: usize) -> Vec<&ChunkFeat> {
    match eng.feats.get(&id) {
        Some(v) => v.iter().collect(),
        None => Vec::new(),
    }
}

struct GroupModel {
    gid: usize,
    profile: Profile,
    mu_d: f64,
    sd_d: f64,
    mu_c: f64,
    sd_c: f64,
}

fn getGroupFromEngine(eng: &Engine, gid: usize, members: &[usize]) -> Result<GroupModel, String> {
    let all: Vec<&ChunkFeat> = members.iter().flat_map(|&d| getChunks(eng, d)).collect();
    let profile = getProfile(&all).ok_or_else(|| "no text".to_string())?;

    let mut samples: Vec<(f64, f64)> = Vec::new();

    if members.len() >= 2 {
        // leave one document out
        for &d in members {
            let rest: Vec<&ChunkFeat> = members
                .iter()
                .filter(|&&o| o != d)
                .flat_map(|&o| getChunks(eng, o))
                .collect();

            if let Some(p) = getProfile(&rest) {
                for c in getChunks(eng, d) {
                    samples.push(measure(c, &p));
                }
            }
        }
    } else if all.len() >= 3 {
        // leave one chunk out
        for i in 0..all.len() {
            let rest: Vec<&ChunkFeat> = all
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, c)| *c)
                .collect();

            if let Some(p) = getProfile(&rest) {
                samples.push(measure(all[i], &p));
            }
        }
    }

    if samples.len() < 2 {
        return Err("the check requires at least 2 texts, or one with at least some text".to_string());
    }

    let ds: Vec<f64> = samples.iter().map(|s| s.0).collect();
    let cs: Vec<f64> = samples.iter().map(|s| s.1).collect();
    let (mu_d, sd_d) = meanStd(&ds);
    let (mu_c, sd_c) = meanStd(&cs);

    Ok(GroupModel {
        gid,
        profile,
        mu_d,
        sd_d: sd_d.max(0.08 * mu_d).max(1e-6),
        mu_c,
        sd_c: sd_c.max(0.03),
    })
}

fn getModels(
    eng: &Engine,
    docs: &[Doc],
    groups: &[Group],
    exclude: Option<usize>,
) -> (Vec<GroupModel>, HashMap<usize, String>) {
    let mut models = Vec::new();
    let mut why: HashMap<usize, String> = HashMap::new();

    for g in groups {
        let members: Vec<usize> = docs
            .iter()
            .filter(|d| d.group == Some(g.id) && Some(d.id) != exclude)
            .map(|d| d.id)
            .collect();

        if members.is_empty() {
            why.insert(g.id, "no texts".to_string());
            continue;
        }

        match getGroupFromEngine(eng, g.id, &members) {
            Ok(m) => models.push(m),
            Err(e) => {
                why.insert(g.id, e);
            }
        }
    }

    (models, why)
}

fn getMatch(eng: &Engine, doc: usize, models: &[GroupModel]) -> Vec<f64> {
    let chunks = getChunks(eng, doc);
    if chunks.is_empty() || models.is_empty() {
        return vec![0.0; models.len()];
    }

    let mut votes = vec![0usize; models.len()];

    for c in &chunks {
        let mut best: Option<(usize, f64, bool)> = None;

        for (mi, m) in models.iter().enumerate() {
            let (d, cs) = measure(c, &m.profile);
            let zd = (d - m.mu_d) / m.sd_d;
            let zc = (m.mu_c - cs) / m.sd_c;

            let bad = zd.max(-3.0) + zc.max(-3.0);
            let fit = zd <= TOLERANCE && zc <= TOLERANCE;

            if best.map_or(true, |b| bad < b.1) {
                best = Some((mi, bad, fit));
            }
        }

        if let Some((mi, _, true)) = best {
            votes[mi] += 1;
        }
    }

    votes.iter().map(|&v| v as f64 / chunks.len() as f64).collect()
}

fn getCluster(eng: &Engine, ids: &[usize], k: Option<usize>) -> Vec<Vec<usize>> {
    let ids: Vec<usize> = ids.iter().copied().filter(|d| eng.feats.contains_key(d)).collect();
    let n = ids.len();

    // shadow clone references cuz otherwise the same file gets diff fingerprints
    let mut pool: Vec<usize> = ids.clone();
    let mut others: Vec<usize> = eng.feats.keys().copied().filter(|d| !ids.contains(d)).collect();

    others.sort_unstable();
    for d in others {
        if pool.len() >= 40usize.max(n) {
            break;
        }
        pool.push(d);
    }

    let profs: Vec<Profile> = pool
        .iter()
        .filter_map(|&d| getProfile(&getChunks(eng, d)))
        .collect();
    let m = profs.len();

    // pairwise distances
    let mut dd = vec![vec![0.0f64; m]; m];
    let mut cd = vec![vec![0.0f64; m]; m];
    let mut vd: Vec<f64> = Vec::new();
    let mut vc: Vec<f64> = Vec::new();

    for i in 0..m {
        for j in (i + 1)..m {
            let d = profs[i]
                .z
                .iter()
                .zip(&profs[j].z)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>()
                / profs[i].z.len().max(1) as f64;
            let c = 1.0 - sdot(&profs[i].tf, &profs[j].tf);

            dd[i][j] = d;
            dd[j][i] = d;
            cd[i][j] = c;
            cd[j][i] = c;

            vd.push(d);
            vc.push(c);
        }
    }

    let medium = |v: &mut Vec<f64>| -> f64 {
        if v.is_empty() {
            return 1.0;
        }

        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        let x = v[v.len() / 2];

        if x > 1e-9 { x } else { 1.0 }
    };
    let md = medium(&mut vd);
    let mc = medium(&mut vc);

    // average-linkage agglomerative clustering
    let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let mut snaps: Vec<Vec<Vec<usize>>> = vec![clusters.clone()];
    let mut heights: Vec<f64> = Vec::new();

    while clusters.len() > 1 {
        let mut best = (0usize, 1usize, f64::INFINITY);

        for a in 0..clusters.len() {
            for b in (a + 1)..clusters.len() {
                let mut s = 0.0;

                for &i in &clusters[a] {
                    for &j in &clusters[b] {
                        s += dd[i][j] / md + cd[i][j] / mc;
                    }
                }

                let avg = s / (clusters[a].len() * clusters[b].len()) as f64;
                if avg < best.2 {
                    best = (a, b, avg);
                }
            }
        }

        let (a, b, h) = best;
        let moved = clusters.remove(b);
        clusters[a].extend(moved);

        heights.push(h);
        snaps.push(clusters.clone());
    }

    // decide where to cut
    let apply = match k {
        Some(k) => n.saturating_sub(k.max(1)).min(heights.len()),
        None => {
            let mut a = heights.iter().take_while(|&&h| h <= MERGE_CAP).count();

            if a > 1 {
                let mut best = 1.25;
                let mut at = a;

                for i in 0..(a - 1) {
                    let r = heights[i + 1] / heights[i].max(1e-9);
                    if r > best {
                        best = r;
                        at = i + 1;
                    }
                }

                a = at;
            }

            a
        }
    };

    snaps[apply]
        .iter()
        .map(|c| c.iter().map(|&i| ids[i]).collect())
        .collect()
}

const MIN_WORDS: usize = 20;
const SHORT_TEXT_WORDS: usize = 300;
const UNSORTED_DIR: &str = "unsorted";

struct Doc {
    id: usize,
    file: String,
    group: Option<usize>,
    n_words: usize,
    chunks: Vec<RawChunk>,
    path: PathBuf,
}

struct Group {
    id: usize,
    name: String,
    dir: String,
}

struct Eval {
    pct: f64,
    best_other: Option<(String, f64)>,
    short: bool,
}

struct State {
    root: PathBuf,
    docs: Vec<Doc>,
    groups: Vec<Group>,
    next_doc: usize,
    next_group: usize,
    engine: Option<Engine>,
    log: Vec<String>,
}

fn fixName(s: &str) -> String {
    let t: String = s
        .trim()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' || c == '.' || c == ' ' {
                c
            } else {
                '_'
            }
        })
        .collect();

    let t: String = t
        .trim_matches(|c: char| c == '.' || c == ' ')
        .chars()
        .take(80)
        .collect();

    if t.is_empty() { "unnamed".to_string() } else { t }
}

fn fixFileDir(name: &str) -> String {
    let base = name.rsplit(|c: char| c == '/' || c == '\\').next().unwrap_or(name);
    let n = base.len();

    let stem = if n >= 4 && base.is_char_boundary(n - 4) && base[n - 4..].eq_ignore_ascii_case(".txt") {
        &base[..n - 4]
    } else {
        base
    };

    format!("{}.txt", fixName(stem))
}

impl State {
    fn update(root: PathBuf) -> State {
        let _ = fs::create_dir_all(&root);

        let mut st = State {
            root: root.clone(),
            docs: Vec::new(),
            groups: Vec::new(),
            next_doc: 0,
            next_group: 0,
            engine: None,
            log: Vec::new(),
        };

        let mut entries: Vec<PathBuf> = match fs::read_dir(&root) {
            Ok(rd) => rd.filter_map(|e| e.ok()).map(|e| e.path()).collect(),
            Err(_) => Vec::new(),
        };
        entries.sort();

        let mut skipped = 0usize;

        // folders: one group per folder, plus the unsorted one
        for p in &entries {
            if !p.is_dir() {
                continue;
            }

            let name = p
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            if name.starts_with('.') {
                continue;
            }

            let gid = if name == UNSORTED_DIR {
                None
            } else {
                let id = st.next_group;
                st.next_group += 1;
                st.groups.push(Group { id, name: name.clone(), dir: name.clone() });
                Some(id)
            };

            let mut files: Vec<PathBuf> = match fs::read_dir(p) {
                Ok(rd) => rd.filter_map(|e| e.ok()).map(|e| e.path()).collect(),
                Err(_) => Vec::new(),
            };
            files.sort();

            for f in files {
                if f.extension().map_or(false, |x| x == "txt") && st.uploadFile(&f, gid).is_none() {
                    skipped += 1;
                }
            }
        }

        for p in &entries {
            if p.is_file() && p.extension().map_or(false, |x| x == "txt") {
                match st.uploadFile(p, None) {
                    Some(id) => { let _ = st.moveFile(id, None); }
                    None => skipped += 1,
                }
            }
        }

        let mut msg = format!(
            "Workspace '{}' loaded {} texts in {} groups, {} unsorted",
            root.display(),
            st.docs.len(),
            st.groups.len(),
            st.docs.iter().filter(|d| d.group.is_none()).count()
        );
        if skipped > 0 {
            msg.push_str(&format!(" {} unreadable or very short texts skipped", skipped));
        }
        st.log.push(msg);

        st
    }

    fn uploadFile(&mut self, path: &Path, group: Option<usize>) -> Option<usize> {
        let bytes = fs::read(path).ok()?;
        let file = path.file_name()?.to_string_lossy().to_string();

        self.register(file, path.to_path_buf(), group, &bytes).ok()
    }

    fn register(&mut self, file: String, path: PathBuf, group: Option<usize>, bytes: &[u8]) -> Result<usize, String> {
        let text = String::from_utf8_lossy(bytes);
        let n_words = text.split_whitespace().count();

        if n_words < MIN_WORDS {
            return Err(format!(
                "'{}' is too short ({}), need at least this much: {}",
                file, n_words, MIN_WORDS
            ));
        }

        let chunks = process(&text);
        let id = self.next_doc;
        self.next_doc += 1;

        self.docs.push(Doc { id, file, group, n_words, chunks, path });
        self.engine = None;

        Ok(id)
    }

    fn prettyName(&self, g: Option<usize>) -> String {
        match g.and_then(|id| self.groups.iter().find(|x| x.id == id)) {
            Some(gr) => gr.name.clone(),
            None => "Unsorted".to_string(),
        }
    }

    fn file(&self, id: usize) -> String {
        self.docs
            .iter()
            .find(|d| d.id == id)
            .map(|d| d.file.clone())
            .unwrap_or_else(|| "?".to_string())
    }

    fn fileDir(&self, g: Option<usize>) -> PathBuf {
        match g.and_then(|id| self.groups.iter().find(|x| x.id == id)) {
            Some(gr) => self.root.join(&gr.dir),
            None => self.root.join(UNSORTED_DIR),
        }
    }

    fn fingerprint(&self, dir: &Path, file: &str) -> String {
        if !dir.join(file).exists() {
            return file.to_string();
        }

        let (stem, ext) = match file.rsplit_once('.') {
            Some((s, e)) => (s.to_string(), format!(".{}", e)),
            None => (file.to_string(), String::new()),
        };

        let mut i = 2;
        loop {
            let cand = format!("{}_{}{}", stem, i, ext);
            if !dir.join(&cand).exists() {
                return cand;
            }
            i += 1;
        }
    }

    fn addText(&mut self, name: &str, bytes: &[u8], group: Option<usize>) -> Result<usize, String> {
        let dir = self.fileDir(group);
        fs::create_dir_all(&dir).map_err(|e| format!("Cannot create folder: {}", e))?;

        let file = self.fingerprint(&dir, &fixFileDir(name));
        let path = dir.join(&file);
        let id = self.register(file.clone(), path.clone(), group, bytes)?;

        if let Err(e) = fs::write(&path, bytes) {
            self.docs.pop();
            self.engine = None;
            return Err(format!("Cannot save '{}': {}", file, e));
        }

        Ok(id)
    }

    fn moveFile(&mut self, id: usize, group: Option<usize>) -> Result<(), String> {
        if let Some(g) = group {
            if !self.groups.iter().any(|x| x.id == g) {
                return Err("not a group".to_string());
            }
        }

        let idx = self
            .docs
            .iter()
            .position(|d| d.id == id)
            .ok_or_else(|| "unknown text".to_string())?;

        let dir = self.fileDir(group);
        if self.docs[idx].group == group && self.docs[idx].path.parent() == Some(dir.as_path()) {
            return Ok(());
        }

        fs::create_dir_all(&dir).map_err(|e| format!("Cannot create folder: {}", e))?;

        let old = self.docs[idx].path.clone();
        let file = self.fingerprint(&dir, &self.docs[idx].file);
        let new = dir.join(&file);
        fs::rename(&old, &new).map_err(|e| format!("cannot move '{}': {}", file, e))?;

        let d = &mut self.docs[idx];
        d.file = file;
        d.path = new;
        d.group = group;

        Ok(())
    }

    fn deleteFile(&mut self, id: usize) -> Result<String, String> {
        let idx = self
            .docs
            .iter()
            .position(|d| d.id == id)
            .ok_or_else(|| "unknown text".to_string())?;

        let d = self.docs.remove(idx);
        let _ = fs::remove_file(&d.path);
        self.engine = None;

        Ok(format!("deleted '{}'", d.file))
    }

    fn newGroup(&mut self, name: &str) -> Result<usize, String> {
        let name = name.trim();
        if name.is_empty() {
            return Err("not a group".to_string());
        }

        let dir = fixName(name);
        let clash = dir.eq_ignore_ascii_case(UNSORTED_DIR)
            || self
                .groups
                .iter()
                .any(|g| g.dir.eq_ignore_ascii_case(&dir) || g.name.eq_ignore_ascii_case(name));
        if clash {
            return Err(format!("Name already used: '{}'", name));
        }

        fs::create_dir_all(self.root.join(&dir)).map_err(|e| format!("cannot create folder: {}", e))?;

        let id = self.next_group;
        self.next_group += 1;
        self.groups.push(Group { id, name: name.to_string(), dir });

        Ok(id)
    }

    fn renameGroup(&mut self, gid: usize, name: &str) -> Result<String, String> {
        let name = name.trim();
        if name.is_empty() {
            return Err("a name is needed".to_string());
        }

        let idx = self
            .groups
            .iter()
            .position(|g| g.id == gid)
            .ok_or_else(|| "not a group".to_string())?;

        let dir = fixName(name);
        let clash = dir.eq_ignore_ascii_case(UNSORTED_DIR)
            || self
                .groups
                .iter()
                .any(|g| g.id != gid && (g.dir.eq_ignore_ascii_case(&dir) || g.name.eq_ignore_ascii_case(name)));
        if clash {
            return Err(format!("Name already used: '{}'", name));
        }

        let old = self.root.join(&self.groups[idx].dir);
        let new = self.root.join(&dir);

        if old != new {
            if old.exists() {
                if !old.to_string_lossy().eq_ignore_ascii_case(&new.to_string_lossy()) {
                    let _ = fs::remove_dir(&new); // replace
                }
                fs::rename(&old, &new).map_err(|e| format!("cannot rename folder: {}", e))?;
            }

            for d in self.docs.iter_mut().filter(|d| d.group == Some(gid)) {
                d.path = new.join(&d.file);
            }
        }

        let old_name = self.groups[idx].name.clone();
        self.groups[idx].name = name.to_string();
        self.groups[idx].dir = dir;

        Ok(format!("renamed '{}': '{}'", old_name, name))
    }

    fn deleteGroup(&mut self, gid: usize) -> Result<String, String> {
        let idx = self
            .groups
            .iter()
            .position(|g| g.id == gid)
            .ok_or_else(|| "not a group".to_string())?;

        let ids: Vec<usize> = self
            .docs
            .iter()
            .filter(|d| d.group == Some(gid))
            .map(|d| d.id)
            .collect();
        for id in &ids {
            self.moveFile(*id, None)?;
        }

        let g = self.groups.remove(idx);
        let _ = fs::remove_dir(self.root.join(&g.dir));

        Ok(format!("group '{}' removed, {} files unsorted", g.name, ids.len()))
    }

    fn next(&self) -> String {
        let mut n = 1;

        loop {
            let name = format!("Author {}", n);
            if !self.groups.iter().any(|g| g.name.eq_ignore_ascii_case(&name)) {
                return name;
            }
            n += 1;
        }
    }

    fn evaluate(&mut self, doc_id: usize, target: usize) -> Result<Eval, String> {
        if self.engine.is_none() {
            self.engine = Some(newEngine(&self.docs));
        }

        let eng = self.engine.as_ref().unwrap();
        let (models, reasons) = getModels(eng, &self.docs, &self.groups, Some(doc_id));

        let ti = match models.iter().position(|m| m.gid == target) {
            Some(i) => i,
            None => {
                return Err(match reasons.get(&target) {
                    Some(r) => r.clone(),
                    None => "it cannot be used as a reference yet".to_string(),
                })
            }
        };

        let s = getMatch(eng, doc_id, &models);

        let mut other: Option<(usize, f64)> = None;
        for (i, m) in models.iter().enumerate() {
            if i != ti && other.map_or(true, |o| s[i] > o.1) {
                other = Some((m.gid, s[i]));
            }
        }

        let short = self
            .docs
            .iter()
            .find(|d| d.id == doc_id)
            .map_or(false, |d| d.n_words < SHORT_TEXT_WORDS);

        Ok(Eval {
            pct: s[ti],
            best_other: other.map(|(g, p)| (self.prettyName(Some(g)), p)),
            short,
        })
    }

    fn compare(&mut self, id: usize, gid: usize, thr: f64) -> String {
        let file = self.file(id);
        let gname = self.prettyName(Some(gid));
        let current = self.docs.iter().find(|d| d.id == id).and_then(|d| d.group);
        let keep = self.prettyName(current);

        let ev = match self.evaluate(id, gid) {
            Ok(e) => e,
            Err(e) => {
                return format!(
                    "compare failed ('{}', '{}'): {}. remainder: {}",
                    file, gname, e, keep
                )
            }
        };

        let beaten = match &ev.best_other {
            Some((n, p)) if *p > ev.pct + 1e-9 => Some((n.clone(), *p)),
            _ => None,
        };

        let pct = ev.pct * 100.0;
        let need = thr * 100.0;
        let short = if ev.short { " (little comparison data)" } else { "" };

        if ev.pct >= thr && beaten.is_none() {
            if current == Some(gid) {
                return format!("'{}' matches '{}' at {:.0}%{}, group already exists", file, gname, pct, short);
            }

            return match self.moveFile(id, Some(gid)) {
                Ok(()) => format!(
                    "'{}' matches '{}': {:.0}% of passages (needed {:.0}%){}, validated",
                    file, gname, pct, need, short
                ),
                Err(e) => e,
            };
        }

        match beaten {
            Some((n, p)) => format!(
                "'{}' fits '{}' at {:.0}%, but '{}' fits better ({:.0}%){}: failed, remainder: {}.",
                file,
                gname,
                pct,
                n,
                p * 100.0,
                short,
                keep
            ),
            None => format!(
                "'{}' matches '{}' at only {:.0}% (needed {:.0}%){}: failed, remainder: {}.",
                file, gname, pct, need, short, keep
            ),
        }
    }

    fn publicAdd(&mut self, name: &str, body: &[u8], g: Option<usize>, check: bool, thr: f64) -> Vec<String> {
        if let Some(gid) = g {
            if !self.groups.iter().any(|x| x.id == gid) {
                return vec!["not a group".to_string()];
            }
        }

        let has_ref = g.map_or(false, |gid| self.docs.iter().any(|d| d.group == Some(gid)));

        // add to unsorted first, then check against the group
        if let (Some(gid), true) = (g, check && has_ref) {
            return match self.addText(name, body, None) {
                Ok(id) => vec![self.compare(id, gid, thr)],
                Err(e) => vec![e],
            };
        }

        match self.addText(name, body, g) {
            Ok(id) => {
                let extra = if check && !has_ref {
                    " no texts, using the file as the first reference "
                } else {
                    ""
                };
                vec![format!("Added '{}' to {}.{}", self.file(id), self.prettyName(g), extra)]
            }
            Err(e) => vec![e],
        }
    }

    fn sortAll(&mut self, k: Option<usize>, thr: f64) -> Vec<String> {
        let unsorted: Vec<usize> = self
            .docs
            .iter()
            .filter(|d| d.group.is_none())
            .map(|d| d.id)
            .collect();
        if unsorted.is_empty() {
            return vec!["no texts to sort".to_string()];
        }

        if self.engine.is_none() {
            self.engine = Some(newEngine(&self.docs));
        }

        let mut notes: Vec<String> = Vec::new();
        let mut assigned: Vec<(usize, usize, f64)> = Vec::new();
        let mut leftover: Vec<usize> = Vec::new();
        let mut clusters: Vec<Vec<usize>> = Vec::new();

        {
            let eng = self.engine.as_ref().unwrap();
            let (models, why) = getModels(eng, &self.docs, &self.groups, None);

            for g in &self.groups {
                if let Some(r) = why.get(&g.id) {
                    if self.docs.iter().any(|d| d.group == Some(g.id)) {
                        notes.push(format!("Group '{}' wasnt used as a reference: {}", g.name, r));
                    }
                }
            }

            for &d in &unsorted {
                let s = getMatch(eng, d, &models);
                if s.is_empty() {
                    leftover.push(d);
                    continue;
                }

                let b = argMax(&s);
                if s[b] >= thr {
                    assigned.push((d, models[b].gid, s[b]));
                } else {
                    leftover.push(d);
                }
            }

            if leftover.len() >= 2 {
                clusters = getCluster(eng, &leftover, k);
            }
        }

        let total = unsorted.len();
        let mut lines: Vec<String> = Vec::new();

        // into existing groups
        let mut n_existing = 0usize;
        for (d, g, p) in &assigned {
            let file = self.file(*d);
            let gn = self.prettyName(Some(*g));

            match self.moveFile(*d, Some(*g)) {
                Ok(()) => {
                    n_existing += 1;
                    lines.push(format!("'{}' went to '{}' ({:.0}% match).", file, gn, p * 100.0));
                }
                Err(e) => lines.push(e),
            }
        }

        // into new groups
        let mut placed: HashSet<usize> = HashSet::new();
        let mut n_new_groups = 0usize;
        for cl in &clusters {
            if cl.len() < 2 {
                continue;
            }

            let name = self.next();
            match self.newGroup(&name) {
                Ok(gid) => {
                    let mut files: Vec<String> = Vec::new();

                    for &d in cl {
                        files.push(self.file(d));
                        if self.moveFile(d, Some(gid)).is_ok() {
                            placed.insert(d);
                        }
                    }

                    n_new_groups += 1;
                    lines.push(format!("New group '{}' with {} files: {}", name, cl.len(), files.join(", ")));
                }
                Err(e) => lines.push(e),
            }
        }

        let left: Vec<String> = leftover
            .iter()
            .filter(|&&d| !placed.contains(&d))
            .map(|&d| self.file(d))
            .collect();
        let sorted = n_existing + placed.len();

        let mut out = vec![format!(
            "Sorted {} of {} files: {} into existing groups, {} into {} new groups, {} unsorted",
            sorted,
            total,
            n_existing,
            placed.len(),
            n_new_groups,
            total - sorted
        )];
        out.extend(notes);
        out.extend(lines);

        if !left.is_empty() {
            let mut m = format!("Left unsorted (no good match): {}", left.join(", "));

            if self.groups.is_empty() && total < 3 {
                m.push_str(" Without reference, sorting needs at least 3 texts");
            }

            out.push(m);
        }

        out
    }

    fn bulkLog(&mut self, msgs: &[String]) {
        for m in msgs {
            self.log.push(m.clone());
        }

        if self.log.len() > 80 {
            let cut = self.log.len() - 80;
            self.log.drain(0..cut);
        }
    }
}

const ACCENT: egui::Color32 = egui::Color32::from_rgb(13, 106, 110);
const WARN: egui::Color32 = egui::Color32::from_rgb(200, 105, 60);

enum Dialog {
    NewGroup(String),
    Rename(usize, String),
    DeleteGroup(usize),
    DeleteText(usize),
}

enum Action {
    Sort,
    Pick { group: Option<usize>, check: bool },
    Files { paths: Vec<PathBuf>, group: Option<usize>, check: bool },
    Check(usize, usize),
    Move(usize, Option<usize>),
    NewGroup(String),
    RenameGroup(usize, String),
    DeleteGroup(usize),
    DeleteDoc(usize),
    Open(Dialog),
}

struct App {
    state: State,
    threshold_pct: f64,
    authors: usize,
    dialog: Option<Dialog>,
    focus_dialog: bool,
    fresh: usize,
    group_rects: Vec<(usize, egui::Rect)>,
}

fn shorten(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let t: String = s.chars().take(max.saturating_sub(1)).collect();
        format!("{},", t)
    }
}

fn button(text: &str) -> impl egui::Widget {
    egui::Button::new(egui::RichText::new(text.to_string()).strong().color(egui::Color32::WHITE)).fill(ACCENT)
}

fn row(ui: &mut egui::Ui, state: &State, d: &Doc, max_chars: usize, actions: &mut Vec<Action>) {
    ui.push_id(d.id, |ui| {
        ui.horizontal(|ui| {
            ui.label(shorten(&d.file, max_chars)).on_hover_text(format!(
                "{}\n{} words, {} passages",
                d.file,
                d.n_words,
                d.chunks.len()
            ));
            ui.label(egui::RichText::new(format!("{} words", d.n_words)).weak().small());

            if d.group.is_none() && !state.groups.is_empty() {
                ui.menu_button("Check against: ", |ui| {
                    for g in &state.groups {
                        if ui.button(g.name.as_str()).clicked() {
                            actions.push(Action::Check(d.id, g.id));
                            ui.close_menu();
                        }
                    }
                });
            }

            ui.menu_button("Move to: ", |ui| {
                if ui.button("Unsorted").clicked() {
                    actions.push(Action::Move(d.id, None));
                    ui.close_menu();
                }

                for g in &state.groups {
                    if ui.button(g.name.as_str()).clicked() {
                        actions.push(Action::Move(d.id, Some(g.id)));
                        ui.close_menu();
                    }
                }
            });

            if ui.small_button("Delete").clicked() {
                actions.push(Action::Open(Dialog::DeleteText(d.id)));
            }
        });
    });
}

fn groupFrame(
    ui: &mut egui::Ui,
    state: &State,
    g: &Group,
    actions: &mut Vec<Action>,
    rects: &mut Vec<(usize, egui::Rect)>,
) {
    let docs: Vec<&Doc> = state.docs.iter().filter(|d| d.group == Some(g.id)).collect();
    let total_words: usize = docs.iter().map(|d| d.n_words).sum();
    let passages: usize = docs.iter().map(|d| d.chunks.len()).sum();
    let ready = docs.len() >= 2 || passages >= 3;

    let resp = egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_width(ui.available_width());

        ui.horizontal(|ui| {
            ui.heading(g.name.as_str());
            ui.label(egui::RichText::new(format!("{} files, {} words", docs.len(), total_words)).weak());
        });
        ui.separator();

        if docs.is_empty() {
            ui.label(egui::RichText::new("add texts to start").weak());
        }

        for d in &docs {
            row(ui, state, d, 22, actions);
        }

        if !docs.is_empty() && !ready {
            ui.colored_label(WARN, "Too little text, add more references");
        }

        ui.add_space(6.0);

        ui.horizontal_wrapped(|ui| {
            if ui.button("Add with a check").clicked() {
                actions.push(Action::Pick { group: Some(g.id), check: true });
            }

            if ui.button("Add as known").clicked() {
                actions.push(Action::Pick { group: Some(g.id), check: false });
            }

            if ui.button("Rename").clicked() {
                actions.push(Action::Open(Dialog::Rename(g.id, g.name.clone())));
            }

            if ui.button("Remove").clicked() {
                actions.push(Action::Open(Dialog::DeleteGroup(g.id)));
            }
        });
    });

    rects.push((g.id, resp.response.rect));
    ui.add_space(8.0);
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, state: State) -> Self {
        cc.egui_ctx.style_mut(|s| {
            s.spacing.item_spacing = egui::vec2(8.0, 6.0);
            s.spacing.button_padding = egui::vec2(8.0, 4.0);
        });

        App {
            state,
            threshold_pct: 60.0,
            authors: 0,
            dialog: None,
            focus_dialog: false,
            fresh: 1,
            group_rects: Vec::new(),
        }
    }

    fn showDrops(&self, ctx: &egui::Context, actions: &mut Vec<Action>) {
        let files = ctx.input(|i| i.raw.dropped_files.clone());
        if files.is_empty() {
            return;
        }

        let pos = ctx.input(|i| i.pointer.hover_pos().or(i.pointer.latest_pos()));
        let group = pos.and_then(|p| {
            self.group_rects.iter().find(|(_, r)| r.contains(p)).map(|(g, _)| *g)
        });

        let paths: Vec<PathBuf> = files.into_iter().filter_map(|f| f.path).collect();
        if !paths.is_empty() {
            actions.push(Action::Files { paths, group, check: group.is_some() });
        }
    }

    fn drawTop(&mut self, ctx: &egui::Context, actions: &mut Vec<Action>) {
        egui::TopBottomPanel::top("top").show(ctx, |ui| {
            ui.add_space(4.0);

            ui.horizontal_wrapped(|ui| {
                ui.heading("MAN v1.0.1");
                ui.separator();

                ui.label("Match needed");
                ui.add(egui::Slider::new(&mut self.threshold_pct, 30.0..=95.0).step_by(5.0).suffix("%"));

                ui.label("Authors (0 = auto)");
                ui.add(egui::DragValue::new(&mut self.authors).speed(0.1));

                if ui.add(button("Sort unsorted files")).clicked() {
                    actions.push(Action::Sort);
                }

                if ui.button("New group").clicked() {
                    actions.push(Action::Open(Dialog::NewGroup(String::new())));
                }
            });

            ui.add_space(4.0);
        });
    }

    fn drawSummary(&mut self, ctx: &egui::Context) {
        let state = &self.state;
        let fresh = self.fresh;

        egui::TopBottomPanel::bottom("recap")
            .resizable(true)
            .default_height(190.0)
            .show(ctx, |ui| {
                ui.add_space(4.0);
                ui.heading("Summary");

                let words: usize = state.docs.iter().map(|d| d.n_words).sum();
                let unsorted = state.docs.iter().filter(|d| d.group.is_none()).count();

                ui.label(
                    egui::RichText::new(format!(
                        "{} files ({} words), {} groups, {} unsorted Folder: {}",
                        state.docs.len(),
                        words,
                        state.groups.len(),
                        unsorted,
                        state.root.display()
                    ))
                    .weak(),
                );
                ui.separator();

                egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    for (i, m) in state.log.iter().rev().enumerate() {
                        if i < fresh {
                            ui.label(egui::RichText::new(m.as_str()).strong());
                        } else {
                            ui.label(m.as_str());
                        }
                    }
                });
            });
    }

    fn drawUnsorted(&mut self, ctx: &egui::Context, actions: &mut Vec<Action>) {
        let state = &self.state;

        egui::SidePanel::left("unsorted")
            .default_width(470.0)
            .min_width(380.0)
            .show(ctx, |ui| {
                let un: Vec<&Doc> = state.docs.iter().filter(|d| d.group.is_none()).collect();

                ui.add_space(4.0);

                ui.horizontal(|ui| {
                    ui.heading(format!("Unsorted ({})", un.len()));
                    if ui.button("Add files").clicked() {
                        actions.push(Action::Pick { group: None, check: false });
                    }
                });
                ui.separator();

                egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    if un.is_empty() {
                        ui.label(egui::RichText::new("all sorted").weak());
                    }

                    for d in &un {
                        row(ui, state, d, 26, actions);
                    }
                });
            });
    }

    fn drawGroups(&mut self, ctx: &egui::Context, actions: &mut Vec<Action>) {
        let state = &self.state;
        let rects = &mut self.group_rects;
        rects.clear();

        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                if state.groups.is_empty() {
                    ui.add_space(40.0);
                    ui.vertical_centered(|ui| {
                        ui.label(egui::RichText::new("No groups").weak());
                    });
                    return;
                }

                let n = ((ui.available_width() / 420.0).floor() as usize).max(1);

                ui.columns(n, |cols| {
                    for (i, g) in state.groups.iter().enumerate() {
                        groupFrame(&mut cols[i % n], state, g, actions, rects);
                    }
                });
            });
        });
    }

    fn drawContext(&mut self, ctx: &egui::Context, actions: &mut Vec<Action>) {
        let mut outcome: Option<bool> = None;

        if let Some(dialog) = self.dialog.as_mut() {
            let state = &self.state;
            let focus = &mut self.focus_dialog;

            let (title, ok) = match &*dialog {
                Dialog::NewGroup(_) => ("New group", "Create"),
                Dialog::Rename(..) => ("Rename group", "Rename"),
                Dialog::DeleteGroup(_) => ("Remove group", "Remove"),
                Dialog::DeleteText(_) => ("Delete file", "Delete"),
            };

            egui::Window::new(title)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    match dialog {
                        Dialog::NewGroup(text) => {
                            ui.label("Name for the new group");
                            let r = ui.text_edit_singleline(text);

                            if *focus {
                                r.request_focus();
                                *focus = false;
                            }

                            if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                                outcome = Some(true);
                            }
                        }
                        Dialog::Rename(_, text) => {
                            ui.label("New name for the group");
                            let r = ui.text_edit_singleline(text);

                            if *focus {
                                r.request_focus();
                                *focus = false;
                            }

                            if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                                outcome = Some(true);
                            }
                        }
                        Dialog::DeleteGroup(g) => {
                            ui.label(format!(
                                "Remove group '{}'",
                                state.prettyName(Some(*g))
                            ));
                        }
                        Dialog::DeleteText(id) => {
                            ui.label(format!(
                                "Delete '{}'",
                                state.file(*id)
                            ));
                        }
                    }

                    ui.add_space(8.0);

                    ui.horizontal(|ui| {
                        if ui.add(button(ok)).clicked() {
                            outcome = Some(true);
                        }
                        if ui.button("Cancel").clicked() {
                            outcome = Some(false);
                        }
                    });
                });

            if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                outcome = Some(false);
            }
        }

        match outcome {
            Some(true) => {
                if let Some(done) = self.dialog.take() {
                    actions.push(match done {
                        Dialog::NewGroup(n) => Action::NewGroup(n),
                        Dialog::Rename(g, n) => Action::RenameGroup(g, n),
                        Dialog::DeleteGroup(g) => Action::DeleteGroup(g),
                        Dialog::DeleteText(id) => Action::DeleteDoc(id),
                    });
                }
            }
            Some(false) => self.dialog = None,
            None => {}
        }
    }

    fn drawOverlay(&self, ctx: &egui::Context) {
        if !ctx.input(|i| !i.raw.hovered_files.is_empty()) {
            return;
        }

        let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("drop_overlay")));
        let r = ctx.screen_rect();

        painter.rect_filled(r, 0.0, egui::Color32::from_black_alpha(150));
        painter.text(
            r.center(),
            egui::Align2::CENTER_CENTER,
            "Drop texts here",
            egui::FontId::proportional(22.0),
            egui::Color32::WHITE,
        );
    }

    fn addFiles(&mut self, paths: Vec<PathBuf>, group: Option<usize>, check: bool, thr: f64) -> Vec<String> {
        let mut out = Vec::new();

        for p in paths {
            let name = p
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "file.txt".to_string());

            match fs::read(&p) {
                Ok(bytes) => out.extend(self.state.publicAdd(&name, &bytes, group, check, thr)),
                Err(e) => out.push(format!("Cannot read '{}': {}", name, e)),
            }
        }

        out
    }

    fn apply(&mut self, actions: Vec<Action>) {
        for a in actions {
            let thr = self.threshold_pct / 100.0;

            let msgs: Vec<String> = match a {
                Action::Open(d) => {
                    self.dialog = Some(d);
                    self.focus_dialog = true;
                    continue;
                }
                Action::Sort => {
                    let k = if self.authors > 0 { Some(self.authors) } else { None };
                    self.state.sortAll(k, thr)
                }
                Action::Pick { group, check } => {
                    let picked = rfd::FileDialog::new()
                        .add_filter("Text files", &["txt"])
                        .set_title("Choose files")
                        .pick_files();

                    match picked {
                        Some(paths) => self.addFiles(paths, group, check, thr),
                        None => continue,
                    }
                }
                Action::Files { paths, group, check } => self.addFiles(paths, group, check, thr),
                Action::Check(d, g) => vec![self.state.compare(d, g, thr)],
                Action::Move(d, g) => match self.state.moveFile(d, g) {
                    Ok(()) => vec![format!(
                        "Moved '{}' to {}",
                        self.state.file(d),
                        self.state.prettyName(g)
                    )],
                    Err(e) => vec![e],
                },
                Action::NewGroup(n) => match self.state.newGroup(&n) {
                    Ok(_) => vec![format!("Created group '{}'", n.trim())],
                    Err(e) => vec![e],
                },
                Action::RenameGroup(g, n) => vec![self.state.renameGroup(g, &n).unwrap_or_else(|e| e)],
                Action::DeleteGroup(g) => vec![self.state.deleteGroup(g).unwrap_or_else(|e| e)],
                Action::DeleteDoc(d) => vec![self.state.deleteFile(d).unwrap_or_else(|e| e)],
            };

            self.fresh = msgs.len();
            self.state.bulkLog(&msgs);
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let mut actions: Vec<Action> = Vec::new();

        self.showDrops(ctx, &mut actions);
        self.drawTop(ctx, &mut actions);
        self.drawSummary(ctx);
        self.drawUnsorted(ctx, &mut actions);
        self.drawGroups(ctx, &mut actions);
        self.drawContext(ctx, &mut actions);
        self.drawOverlay(ctx);

        self.apply(actions);
    }
}

fn getWorkspace() -> String {
    match env::var_os("HOME").or_else(|| env::var_os("USERPROFILE")) {
        Some(h) => PathBuf::from(h).join("MAN").to_string_lossy().to_string(),
        None => "workspace".to_string(),
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();

    let workspace = args.get(0).cloned().unwrap_or_else(getWorkspace);
    let state = State::update(PathBuf::from(&workspace));

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("MAN")
            .with_inner_size([1280.0, 820.0])
            .with_min_inner_size([900.0, 560.0]),
        ..Default::default()
    };

    if let Err(e) = eframe::run_native("MAN", options, Box::new(move |cc| Ok(Box::new(App::new(cc, state))))) {
        eprintln!("something went wrong: {}", e);
        std::process::exit(1);
    }
}