"""Inspect LanceDB contents from a debug directory."""
import sys
import lancedb
import pandas as pd
import json


def inspect_lancedb(debug_dir: str):
    """Inspect LanceDB text and image stores."""
    print("=" * 100)
    print(f"🔍 INSPECTING LANCEDB IN: {debug_dir}")
    print("=" * 100)

    # Text store - INDEX.MD CONTENT
    print("\n" + "=" * 100)
    print("📄 TEXT STORE - INDEX.MD CONTENT")
    print("=" * 100)
    try:
        db_text = lancedb.connect(f"{debug_dir}/lance_db_text")
        table_text = db_text.open_table("text_collection")
        df_text = table_text.to_pandas()

        print(f"\n📊 Total text documents: {len(df_text)}")
        print(f"📋 Columns: {list(df_text.columns)}\n")

        if len(df_text) > 0:
            pd.set_option("display.max_columns", None)
            pd.set_option("display.max_colwidth", None)
            pd.set_option("display.width", None)

            for idx, row in df_text.iterrows():
                print(f"\n{'═' * 100}")
                print(f"📝 TEXT DOCUMENT #{idx}")
                print(f"{'═' * 100}")

                # Extract and format text content (index.md)
                text_content = row.get("text", "")
                metadata = row.get("metadata", {})

                # Show metadata first
                print(f"\n📌 METADATA:")
                print(f"{'─' * 100}")
                if isinstance(metadata, dict) and metadata:
                    for key, value in sorted(metadata.items()):
                        # TODO: Truncate long values for readability
                        value_str = str(value)
                        print(f"  {key}: {value_str}")
                elif isinstance(metadata, dict):
                    print("  (empty metadata dict)")
                else:
                    print(f"  {metadata}")

                # Show full index.md content
                print(f"\n📄 INDEX.MD CONTENT:")
                print(f"{'─' * 100}")
                if text_content:
                    print(text_content)
                else:
                    print("  ⚠️  No text content")

                # Show vector info
                vector = row.get("vector", [])
                print(f"\n🔢 VECTOR: [embedding with {len(vector)} dimensions]")
                print(f"{'═' * 100}")
        else:
            print("⚠️  NO TEXT DOCUMENTS STORED")
    except Exception as e:
        print(f"❌ Error reading text store: {e}")

    # Image store
    print("\n" + "=" * 100)
    print("🖼️  IMAGE STORE - FRAME COLLECTION")
    print("=" * 100)
    try:
        db_image = lancedb.connect(f"{debug_dir}/lance_db_image")
        table_image = db_image.open_table("image_collection")
        df_image = table_image.to_pandas()

        print(f"\n📊 Total image documents: {len(df_image)}")
        print(f"📋 Columns: {list(df_image.columns)}\n")

        if len(df_image) > 0:
            # Show summary table of all images
            print(f"{'═' * 100}")
            print(f"🎬 IMAGES SUMMARY (showing first 10)")
            print(f"{'═' * 100}\n")

            # Create summary table
            print(f"{'#':<4} {'File Path':<60} {'Vector Dims':<15}")
            print(f"{'─' * 4} {'─' * 60} {'─' * 15}")

            for idx, row in df_image.head(10).iterrows():
                file_path = (
                    row.get("metadata", {}).get("file_path", "N/A")
                    if isinstance(row.get("metadata"), dict)
                    else "N/A"
                )
                # Shorten path to show just filename
                if file_path != "N/A":
                    file_path = file_path.split("/")[-1] if "/" in file_path else file_path
                vector_dims = len(row.get("vector", []))
                print(f"{idx:<4} {file_path:<60} {vector_dims:<15}")

            if len(df_image) > 10:
                print(f"\n... and {len(df_image) - 10} more image documents\n")

            # Show detailed view of first 3 images
            print(f"\n{'═' * 100}")
            print(f"📸 DETAILED VIEW (first 3 images)")
            print(f"{'═' * 100}")

            for idx, row in df_image.head(3).iterrows():
                print(f"\n{'─' * 100}")
                print(f"🖼️  IMAGE DOCUMENT #{idx}")
                print(f"{'─' * 100}")

                metadata = row.get("metadata", {})

                # Show metadata
                print(f"\n📌 METADATA:")
                if isinstance(metadata, dict):
                    for key, value in metadata.items():
                        print(f"  {key}: {value}")
                else:
                    print(f"  {metadata}")

                # Show vector and image info
                vector = row.get("vector", [])
                print(f"\n🔢 VECTOR: [embedding with {len(vector)} dimensions]")
                print(f"🎨 IMAGE: [binary image data]")
                print(f"{'─' * 100}")
        else:
            print("⚠️  NO IMAGE DOCUMENTS STORED")
    except Exception as e:
        print(f"❌ Error reading image store: {e}")

    print("\n" + "=" * 100)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("=" * 100)
        print("📖 LanceDB Inspector - View index.md and image collection contents")
        print("=" * 100)
        print("\n💡 Usage: python inspect_lancedb.py <debug_directory>")
        
        print("=" * 100)
        sys.exit(1)

    debug_dir = sys.argv[1]
    inspect_lancedb(debug_dir)
