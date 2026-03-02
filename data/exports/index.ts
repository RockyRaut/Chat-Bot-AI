import * as fs from "fs";
import * as path from "path";

const exportsDir = __dirname;

const folders = fs
  .readdirSync(exportsDir, { withFileTypes: true })
  .filter((d) => d.isDirectory())
  .sort((a, b) => a.name.localeCompare(b.name));

let grandTotal = 0;

for (const folder of folders) {
  const folderPath = path.join(exportsDir, folder.name);
  const jsonFiles = fs
    .readdirSync(folderPath)
    .filter((f) => f.endsWith(".json"));

  let folderCount = 0;

  for (const file of jsonFiles) {
    const filePath = path.join(folderPath, file);
    try {
      const data = JSON.parse(fs.readFileSync(filePath, "utf-8"));
      if (Array.isArray(data.messages)) {
        folderCount += data.messages.length;
      }
    } catch {
      console.error(`Failed to parse: ${filePath}`);
    }
  }

  console.log(`${folder.name}: ${folderCount} messages`);
  grandTotal += folderCount;
}

console.log(`\nTotal: ${grandTotal} messages`);
