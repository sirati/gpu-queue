//! Lightweight, zero-subprocess Git metadata discovery (short commit SHA and worktree/branch name)
//! from a working directory. Walks upward to find `.git` (either a directory or a worktree `.git` file).

use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GitMeta {
    pub commit: Option<String>,
    pub branch: Option<String>,
}

/// Discovers short commit SHA (12 hex chars) and branch/worktree name from `dir`.
pub fn detect(dir: &Path) -> GitMeta {
    let Some(root) = find_git_root(dir) else {
        return GitMeta::default();
    };
    let dot_git = root.join(".git");
    let (git_dir, common_dir, is_worktree) = match resolve_git_dirs(&dot_git) {
        Some(v) => v,
        None => return GitMeta::default(),
    };
    let head = match fs::read_to_string(git_dir.join("HEAD")) {
        Ok(s) => s.trim().to_string(),
        Err(_) => return GitMeta::default(),
    };
    let (branch_from_head, commit) = if let Some(ref_path) = head.strip_prefix("ref: ") {
        let ref_path = ref_path.trim();
        let branch = ref_path
            .strip_prefix("refs/heads/")
            .unwrap_or(ref_path)
            .to_string();
        let sha = resolve_ref(&git_dir, &common_dir, ref_path);
        (Some(branch), sha)
    } else if head.len() >= 7 && head.bytes().all(|b| b.is_ascii_hexdigit()) {
        (None, Some(head))
    } else {
        (None, None)
    };

    // Prefer branch name; if detached in a worktree, fall back to the worktree directory name.
    let branch = branch_from_head.or_else(|| {
        if is_worktree {
            git_dir
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.to_string())
                .or_else(|| root.file_name().and_then(|s| s.to_str()).map(|s| s.to_string()))
        } else {
            None
        }
    });

    let commit = commit.map(|sha| sha.chars().take(12).collect());
    GitMeta { commit, branch }
}

fn find_git_root(start: &Path) -> Option<PathBuf> {
    let mut cur = start;
    loop {
        if cur.join(".git").exists() {
            return Some(cur.to_path_buf());
        }
        cur = cur.parent()?;
    }
}

fn resolve_git_dirs(dot_git: &Path) -> Option<(PathBuf, PathBuf, bool)> {
    let meta = fs::metadata(dot_git).ok()?;
    if meta.is_dir() {
        return Some((dot_git.to_path_buf(), dot_git.to_path_buf(), false));
    }
    let text = fs::read_to_string(dot_git).ok()?;
    let raw = text.lines().next()?.strip_prefix("gitdir:")?.trim();
    let git_dir = if Path::new(raw).is_absolute() {
        PathBuf::from(raw)
    } else {
        dot_git.parent()?.join(raw)
    };
    let common_dir = fs::read_to_string(git_dir.join("commondir"))
        .ok()
        .map(|s| {
            let trimmed = s.trim();
            if Path::new(trimmed).is_absolute() {
                PathBuf::from(trimmed)
            } else {
                git_dir.join(trimmed)
            }
        })
        .unwrap_or_else(|| git_dir.clone());
    Some((git_dir, common_dir, true))
}

fn resolve_ref(git_dir: &Path, common_dir: &Path, ref_name: &str) -> Option<String> {
    for base in [git_dir, common_dir] {
        if let Ok(content) = fs::read_to_string(base.join(ref_name)) {
            let sha = content.trim();
            if sha.len() >= 7 && sha.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Some(sha.to_string());
            }
        }
    }
    // Check packed-refs in common_dir.
    let packed = fs::read_to_string(common_dir.join("packed-refs")).ok()?;
    for line in packed.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with('^') {
            continue;
        }
        if let Some((sha, name)) = line.split_once(' ') {
            if name.trim() == ref_name && sha.len() >= 7 {
                return Some(sha.to_string());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_normal_repo_and_worktree_metadata() {
        let tmp = std::env::temp_dir().join(format!("gpu-queue-git-meta-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let main_repo = tmp.join("repo");
        let git_dir = main_repo.join(".git");
        fs::create_dir_all(git_dir.join("refs/heads/unqualified")).unwrap();
        fs::write(git_dir.join("HEAD"), "ref: refs/heads/unqualified/test-branch\n").unwrap();
        fs::write(
            git_dir.join("refs/heads/unqualified/test-branch"),
            "0123456789abcdef0123456789abcdef01234567\n",
        )
        .unwrap();

        let sub = main_repo.join("a/b");
        fs::create_dir_all(&sub).unwrap();
        let meta = detect(&sub);
        assert_eq!(meta.commit.as_deref(), Some("0123456789ab"));
        assert_eq!(meta.branch.as_deref(), Some("unqualified/test-branch"));

        // Linked worktree with detached HEAD falls back to worktree name.
        let wt_git = git_dir.join("worktrees/my-wt");
        fs::create_dir_all(&wt_git).unwrap();
        fs::write(wt_git.join("commondir"), "../..\n").unwrap();
        fs::write(wt_git.join("HEAD"), "fedcba9876543210fedcba9876543210fedcba98\n").unwrap();
        let wt_dir = tmp.join("wt-checkout");
        fs::create_dir_all(&wt_dir).unwrap();
        fs::write(
            wt_dir.join(".git"),
            format!("gitdir: {}\n", wt_git.display()),
        )
        .unwrap();
        let wt_meta = detect(&wt_dir);
        assert_eq!(wt_meta.commit.as_deref(), Some("fedcba987654"));
        assert_eq!(wt_meta.branch.as_deref(), Some("my-wt"));

        let _ = fs::remove_dir_all(&tmp);
    }
}
