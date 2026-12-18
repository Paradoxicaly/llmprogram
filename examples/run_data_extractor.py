#!/usr/bin/env python3
"""Example script demonstrating the data extractor program."""

import asyncio
from pathlib import Path

from llmprogram import LLMProgram


async def main():
    """Run the data extractor example."""
    # Path to the program YAML file
    program_path = Path(__file__).parent / "data_extractor.yaml"

    # Example text with various entities
    sample_text = """
    New York, March 15, 2024 - TechStartup Inc., a leading artificial intelligence company based in
    San Francisco, California, announced today that it has secured $25 million in Series B funding
    led by Venture Capital Partners. The round was also supported by existing investors including
    Innovation Fund and Tech Accelerator LLC.

    CEO Jennifer Smith stated, "This funding will accelerate our mission to democratize AI technology
    and expand our team by 50 employees over the next 18 months." Smith, who previously served as
    VP of Engineering at Google, founded the company in 2019 with CTO Michael Chen.

    The company, located at 450 Mission Street, San Francisco, CA 94105, has developed a proprietary
    machine learning platform that has attracted over 10,000 customers worldwide. Notable clients
    include Fortune 500 companies such as Microsoft, Amazon, and Apple.

    For more information, contact press@techstartup.com or visit www.techstartup.com.
    Media inquiries can be directed to Sarah Johnson at (415) 555-0123.

    The funding announcement comes just weeks before the company's planned expansion into European
    markets, scheduled for April 2024. TechStartup Inc. plans to open offices in London, UK and
    Berlin, Germany by the end of 2024.
    """

    print("🔄 Initializing data extractor...")

    try:
        async with LLMProgram(str(program_path)) as program:
            print("🔍 Extracting structured data...")

            # Run the extractor
            result = await program(
                text=sample_text.strip(),
                extraction_types=[
                    "people",
                    "organizations",
                    "locations",
                    "dates",
                    "money",
                    "contacts",
                ],
            )

            print("\n" + "=" * 60)
            print("📊 DATA EXTRACTION RESULTS")
            print("=" * 60)

            extracted = result["extracted_data"]

            # Display people
            if extracted.get("people"):
                print(f"\n👥 People ({len(extracted['people'])}):")
                for person in extracted["people"]:
                    conf = f"({person['confidence']:.1%})" if "confidence" in person else ""
                    title = f", {person.get('title', '')}" if person.get("title") else ""
                    org = (
                        f" at {person.get('organization', '')}"
                        if person.get("organization")
                        else ""
                    )
                    print(f"   • {person['name']}{title}{org} {conf}")

            # Display organizations
            if extracted.get("organizations"):
                print(f"\n🏢 Organizations ({len(extracted['organizations'])}):")
                for org in extracted["organizations"]:
                    conf = f"({org['confidence']:.1%})" if "confidence" in org else ""
                    location = f" - {org.get('location', '')}" if org.get("location") else ""
                    org_type = f" [{org.get('type', '')}]" if org.get("type") else ""
                    print(f"   • {org['name']}{org_type}{location} {conf}")

            # Display locations
            if extracted.get("locations"):
                print(f"\n📍 Locations ({len(extracted['locations'])}):")
                for location in extracted["locations"]:
                    conf = f"({location['confidence']:.1%})" if "confidence" in location else ""
                    loc_type = f" [{location.get('type', '')}]" if location.get("type") else ""
                    print(f"   • {location['name']}{loc_type} {conf}")

            # Display dates
            if extracted.get("dates"):
                print(f"\n📅 Dates ({len(extracted['dates'])}):")
                for date_item in extracted["dates"]:
                    conf = f"({date_item['confidence']:.1%})" if "confidence" in date_item else ""
                    context = (
                        f" - {date_item.get('context', '')}" if date_item.get("context") else ""
                    )
                    print(f"   • {date_item['date']}{context} {conf}")

            # Display money
            if extracted.get("money"):
                print(f"\n💰 Money ({len(extracted['money'])}):")
                for money_item in extracted["money"]:
                    conf = f"({money_item['confidence']:.1%})" if "confidence" in money_item else ""
                    currency = money_item.get("currency", "")
                    context = (
                        f" - {money_item.get('context', '')}" if money_item.get("context") else ""
                    )
                    print(f"   • {money_item['amount']} {currency}{context} {conf}")

            # Display contacts
            if extracted.get("contacts"):
                print(f"\n📞 Contacts ({len(extracted['contacts'])}):")
                for contact in extracted["contacts"]:
                    conf = f"({contact['confidence']:.1%})" if "confidence" in contact else ""
                    print(f"   • {contact['type']}: {contact['value']} {conf}")

            # Display summary
            summary = result["summary"]
            print("\n📈 Summary:")
            print(f"   Total entities extracted: {summary['total_entities']}")
            print(f"   Processing notes: {summary['processing_notes']}")

    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

    print("\n✅ Data extraction completed successfully!")
    return 0


if __name__ == "__main__":
    exit(asyncio.run(main()))
