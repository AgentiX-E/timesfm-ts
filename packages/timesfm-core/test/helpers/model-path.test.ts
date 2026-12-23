import { describe, it, expect, afterEach, vi } from 'vitest';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { getTestModelPath } from '../helpers';

const originalModel = process.env.TIMESFM_TEST_MODEL;
const originalDir = process.env.TIMESFM_TEST_MODEL_DIR;

afterEach(() => {
  if (originalModel === undefined) delete process.env.TIMESFM_TEST_MODEL;
  else process.env.TIMESFM_TEST_MODEL = originalModel;
  if (originalDir === undefined) delete process.env.TIMESFM_TEST_MODEL_DIR;
  else process.env.TIMESFM_TEST_MODEL_DIR = originalDir;
  vi.restoreAllMocks();
});

describe('getTestModelPath', () => {
  it('normalises a relative TIMESFM_TEST_MODEL to an absolute path', () => {
    process.env.TIMESFM_TEST_MODEL = 'package.json';
    expect(getTestModelPath()).toBe(path.resolve('package.json'));
  });

  it('warns and returns null when TIMESFM_TEST_MODEL does not exist', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    process.env.TIMESFM_TEST_MODEL = '/definitely/missing/timesfm.onnx';
    expect(getTestModelPath()).toBeNull();
    expect(warn).toHaveBeenCalledOnce();
  });

  it('resolves a model from TIMESFM_TEST_MODEL_DIR', () => {
    delete process.env.TIMESFM_TEST_MODEL;
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'timesfm-path-'));
    try {
      const modelFile = path.join(dir, 'timesfm-2.5.onnx');
      fs.writeFileSync(modelFile, 'stub');
      process.env.TIMESFM_TEST_MODEL_DIR = dir;
      expect(getTestModelPath()).toBe(modelFile);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('continues searching when TIMESFM_TEST_MODEL_DIR has no model', () => {
    delete process.env.TIMESFM_TEST_MODEL;
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'timesfm-empty-'));
    try {
      process.env.TIMESFM_TEST_MODEL_DIR = dir;
      const found = getTestModelPath();
      // Falls through to relative/cache search (null when no model installed).
      expect(found === null || path.isAbsolute(found)).toBe(true);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});
