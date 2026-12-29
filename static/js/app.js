const imageInput = document.getElementById("imageInput");
const previewImage = document.getElementById("previewImage");
const previewEmpty = document.getElementById("previewEmpty");

if (imageInput) {
  imageInput.addEventListener("change", function () {
    const file = this.files && this.files[0];

    if (!file) {
      previewImage.classList.add("hidden");
      previewEmpty.classList.remove("hidden");
      return;
    }

    const reader = new FileReader();

    reader.onload = function (event) {
      previewImage.src = event.target.result;
      previewImage.classList.remove("hidden");
      previewEmpty.classList.add("hidden");
    };

    reader.readAsDataURL(file);
  });
}
