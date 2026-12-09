import { existsSync } from 'node:fs';
import { mkdir, rename, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const outputPath = fileURLToPath(new URL('../public/data/forecast.json.gz', import.meta.url));
const repo = process.env.FORECAST_RELEASE_REPO || 'hom-cv/ai4cities-empire-bins';
const tag = process.env.FORECAST_RELEASE_TAG || 'latest';
const token = process.env.GITHUB_TOKEN || '';
const shouldFetch = process.env.VERCEL === '1' || process.env.FETCH_LATEST_FORECAST === '1' || !existsSync(outputPath);

if (!shouldFetch) {
  console.log('Using local public/data/forecast.json.gz (set FETCH_LATEST_FORECAST=1 to pull from GitHub Release).');
  process.exit(0);
}

async function downloadLatest() {
  if (token) {
    const headers = {
      Authorization: `Bearer ${token}`,
      Accept: 'application/vnd.github+json',
      'User-Agent': 'ai4cities-empire-bins-build',
    };
    const metaRes = await fetch(`https://api.github.com/repos/${repo}/releases/tags/${tag}`, { headers });
    if (!metaRes.ok) {
      throw new Error(`GitHub release lookup failed (${metaRes.status} ${metaRes.statusText})`);
    }
    const release = await metaRes.json();
    const asset = (release.assets || []).find((a) => a.name === 'forecast.json.gz');
    if (!asset) {
      throw new Error(`Release "${tag}" on ${repo} has no forecast.json.gz asset`);
    }
    const assetRes = await fetch(asset.url, {
      headers: { ...headers, Accept: 'application/octet-stream' },
    });
    if (!assetRes.ok) {
      throw new Error(`Asset download failed (${assetRes.status} ${assetRes.statusText})`);
    }
    return Buffer.from(await assetRes.arrayBuffer());
  }

  const url = `https://github.com/${repo}/releases/download/${tag}/forecast.json.gz`;
  const res = await fetch(url, { headers: { 'User-Agent': 'ai4cities-empire-bins-build' } });
  if (!res.ok) {
    throw new Error(`Download failed from ${url} (${res.status} ${res.statusText})`);
  }
  return Buffer.from(await res.arrayBuffer());
}

try {
  console.log(`Fetching forecast.json.gz from ${repo} release "${tag}"...`);
  const bytes = await downloadLatest();
  await mkdir(dirname(outputPath), { recursive: true });
  const tempPath = `${outputPath}.tmp`;
  await writeFile(tempPath, bytes);
  await rename(tempPath, outputPath);
  console.log(`Downloaded ${(bytes.length / (1024 * 1024)).toFixed(1)} MB -> public/data/forecast.json.gz`);
} catch (error) {
  if (existsSync(outputPath)) {
    console.warn(`Warning: ${error.message}. Falling back to committed public/data/forecast.json.gz.`);
  } else {
    console.error(`Failed to fetch forecast.json.gz and no local fallback exists: ${error.message}`);
    process.exit(1);
  }
}
