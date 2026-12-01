import pymupdf
def extract_pdf_text(pdf_path:str) -> str:
    document = pymupdf.open(pdf_path) #pymupdf.open the document 
    text = "" #create the empty string 
    for page in document: 
        text += page.get_text() #get.text() will add text into empty string 

    document.close()

    return text 
