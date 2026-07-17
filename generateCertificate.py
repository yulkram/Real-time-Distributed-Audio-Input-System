from cryptography import x509
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
import datetime
import ipaddress
from cryptography.hazmat.primitives import hashes, serialization

while True:
    localIpAddress = input("Please enter your local ip address:").strip()
    try:
        ipaddress.ip_address(localIpAddress)
        break
    except ValueError:
        print("please enter a valid ip address")

while True:
    try:
        validDays = int(input("Please enter your the valid days for the certificate:").strip())
        if validDays < 1:
            print("valid days must be at least 1 day")
        else:
            break
    except ValueError:
        print("please enter a whole number")

privateKey = rsa.generate_private_key(public_exponent=65537, key_size=2048)
currentTime = datetime.datetime.now(datetime.timezone.utc)
validUntil = currentTime + datetime.timedelta(days=validDays)
certificateName = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, localIpAddress)])
extension = x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(localIpAddress))])

certificate = (
    x509.CertificateBuilder()
    .subject_name(certificateName)
    .issuer_name(certificateName)
    .public_key(privateKey.public_key())
    .serial_number(x509.random_serial_number())
    .not_valid_before(currentTime)
    .not_valid_after(validUntil)
    .add_extension(extension, critical=False)
    .sign(privateKey, hashes.SHA256())
)

private_key_pem = privateKey.private_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PrivateFormat.TraditionalOpenSSL,
    encryption_algorithm=serialization.NoEncryption()
)

with open("key.pem", "wb") as private_key_file:
    private_key_file.write(private_key_pem)
certificate_pem = certificate.public_bytes(serialization.Encoding.PEM)
with open("certificate.pem", "wb") as certificate_file:
    certificate_file.write(certificate_pem)

print("Certificate generated")