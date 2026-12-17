import { type NextRequest, NextResponse } from "next/server"
import { execFile } from "node:child_process"
import { mkdtemp, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { extname, join } from "node:path"
import { promisify } from "node:util"

const exec = promisify(execFile)
const maxUploadBytes = 50 * 1024 * 1024

export async function POST(request: NextRequest) {
  // Allow room for the multipart boundary and headers.
  if (Number(request.headers.get("content-length")) > maxUploadBytes + 64 * 1024) {
    return NextResponse.json({ error: "File must be 50 MiB or smaller" }, { status: 413 })
  }

  let formData: FormData
  try {
    formData = await request.formData()
  } catch {
    return NextResponse.json({ error: "Expected a multipart file upload" }, { status: 400 })
  }

  const file = formData.get("file")
  if (!file || typeof file === "string" || file.size === 0) {
    return NextResponse.json({ error: "No file provided" }, { status: 400 })
  }
  if (file.size > maxUploadBytes) {
    return NextResponse.json({ error: "File must be 50 MiB or smaller" }, { status: 413 })
  }
  if (!file.type.startsWith("image/") && !file.type.startsWith("video/")) {
    return NextResponse.json({ error: "File must be an image or video" }, { status: 400 })
  }

  let directory: string | undefined
  try {
    directory = await mkdtemp(join(tmpdir(), "c2pa-verify-"))
    const extension = extname(file.name).toLowerCase()
    const filepath = join(directory, "upload" + (/^\.[a-z0-9]{1,10}$/.test(extension) ? extension : ""))
    await writeFile(filepath, Buffer.from(await file.arrayBuffer()))

    const python = process.env.PYTHON_EXECUTABLE || (process.platform === "win32" ? "python" : "python3")
    const { stdout } = await exec(python, ["scripts/verify_wrapper.py", filepath], {
      timeout: 120_000,
      maxBuffer: 1024 * 1024,
    })
    // The wrapper emits the JSON response on its final line.
    const result = JSON.parse(stdout.trim().split(/\r?\n/).at(-1) ?? "")
    return NextResponse.json(result)
  } catch (error) {
    console.error("Media verification failed", error instanceof Error ? error.name : "Unknown error")
    return NextResponse.json(
      {
        error: "Verification failed",
        has_seal: false,
        is_valid: false,
        source_type: "ERROR",
        confidence: 0.0,
        details: {},
      },
      { status: 500 },
    )
  } finally {
    if (directory) await rm(directory, { recursive: true, force: true }).catch(() => undefined)
  }
}
