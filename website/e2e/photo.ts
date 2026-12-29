export const photoUrl = "https://photos.invalid/p.jpg";
export const photo = (width = 1000) => ({ contentType: "image/svg+xml", body: `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="2000"/>` });
