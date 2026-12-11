import pytest

from rag_bench.schema import Document

PARAGRAPH = (
    "The Saturn V was a super heavy-lift launch vehicle developed by NASA under the Apollo "
    "program for human exploration of the Moon. It was a three-stage liquid-fueled rocket.\n\n"
)


@pytest.fixture
def docs() -> list[Document]:
    return [
        Document("saturn-v", "Saturn V", "https://example.org/saturn", PARAGRAPH * 12),
        Document(
            "apollo-11",
            "Apollo 11",
            "https://example.org/apollo",
            "Apollo 11 landed on the Moon on July 20, 1969. Neil Armstrong and Buzz Aldrin "
            "walked on the surface while Michael Collins orbited in the command module.\n\n"
            * 10
            + "The lunar module of the mission was named Eagle by its crew.",
        ),
    ]
